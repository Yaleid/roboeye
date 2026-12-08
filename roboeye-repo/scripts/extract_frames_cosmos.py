"""第 2 步: 按清单抽帧。每个 episode 从外部相机 exterior_1_left 取 4 帧 (5%/35%/65%/95% 处),
存为 data/frames/<episode>/<k>.jpg。
默认 stream 模式: 通过 HfFileSystem 只读取需要的字节, 不下载整个视频文件;
如果 stream 模式报错, 改用 --mode download (整个文件下载到 HF 缓存)。
已经抽好的 episode 会自动跳过, 中断后重跑即可续上。
补抽其他位置: --fracs 0.20,0.50,0.80 --slot-offset 4  -> 存为 4.jpg, 5.jpg, 6.jpg (原来的 0-3 不动)。"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import av
import pandas as pd

REPO = "nvidia/Cosmos3-DROID"
CAM = "exterior_image_1_left"
FRACS = (0.05, 0.35, 0.65, 0.95)


def video_path(chunk, file):
    return f"success/videos/observation.image.{CAM}/chunk-{chunk:03d}/file-{file:03d}.mp4"


def open_video(path, mode):
    if mode == "stream":
        from huggingface_hub import HfFileSystem
        return HfFileSystem().open(f"datasets/{REPO}/{path}", "rb", block_size=4 * 2**20)
    if mode == "download":
        from huggingface_hub import hf_hub_download
        return open(hf_hub_download(REPO, path, repo_type="dataset"), "rb")
    return open(path, "rb")  # local: path 是本地文件 (测试用)


def grab(container, stream, targets):
    """对每个目标时间点 seek 到前一个关键帧, 再向后解码到第一个 >= t 的帧。"""
    out = []
    for t in targets:
        container.seek(int(t / stream.time_base), stream=stream, backward=True, any_frame=False)
        got = None
        for fr in container.decode(stream):
            if fr.time is None:
                continue
            got = fr
            if fr.time >= t - 1e-3:
                break
        out.append(got)
    return out


def process_file(job):
    path, rows, out_dir, mode, fracs, off = job
    results = []
    try:
        with open_video(path, mode) as fh, av.open(fh) as c:
            s = c.streams.video[0]
            for r in rows:
                ep = int(r["episode_index"])
                d = os.path.join(out_dir, f"{ep:06d}")
                if all(os.path.exists(f"{d}/{off + k}.jpg") for k in range(len(fracs))):
                    results.append((ep, "cached", ""))
                    continue
                os.makedirs(d, exist_ok=True)
                try:
                    t0, t1 = float(r["from_ts"]), float(r["to_ts"])
                    dur = max(t1 - t0 - 1 / 15, 0.0)
                    frames = grab(c, s, [t0 + f * dur for f in fracs])
                    for k, fr in enumerate(frames):
                        if fr is None:
                            raise RuntimeError(f"no frame for slot {k}")
                        fr.to_image().save(f"{d}/{off + k}.jpg", quality=90)
                    results.append((ep, "ok", ""))
                except Exception as e:  # noqa: BLE001
                    results.append((ep, "fail", repr(e)[:300]))
    except Exception as e:  # noqa: BLE001
        results += [(int(r["episode_index"]), "fail", f"open: {e!r}"[:300]) for r in rows]
    return results


def make_preview(out_dir, eps, dest, n=8):
    from PIL import Image
    eps = [e for e in eps if os.path.exists(f"{out_dir}/{e:06d}/0.jpg")][:n]
    if not eps:
        return
    w, h = Image.open(f"{out_dir}/{eps[0]:06d}/0.jpg").size
    w, h = w // 2, h // 2
    sheet = Image.new("RGB", (w * len(FRACS), h * len(eps)))
    for i, e in enumerate(eps):
        for k in range(len(FRACS)):
            im = Image.open(f"{out_dir}/{e:06d}/{k}.jpg").resize((w, h))
            sheet.paste(im, (k * w, i * h))
    sheet.save(dest, quality=85)
    print("预览图:", dest, "| episodes:", eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stream", "download"], default="stream")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个 episode (测试用)")
    ap.add_argument("--fracs", default=",".join(map(str, FRACS)), help="抽帧位置 (片段时长的比例)")
    ap.add_argument("--slot-offset", type=int, default=0, help="文件编号从几开始")
    args = ap.parse_args()

    fracs = tuple(float(x) for x in args.fracs.split(","))
    off = args.slot_offset
    re_dir = os.environ["RE"]
    out_dir = f"{re_dir}/data/frames_cosmos"
    man = pd.read_parquet(f"{re_dir}/data/manifest_cosmos.parquet")
    if args.limit:
        man = man.head(args.limit)
    jobs = []
    for (chunk, file), g in man.groupby(["chunk", "file"]):
        rows = g.sort_values("from_ts")[["episode_index", "from_ts", "to_ts"]].to_dict("records")
        jobs.append((video_path(int(chunk), int(file)), rows, out_dir, args.mode, fracs, off))
    print(f"episodes: {len(man)} | video files: {len(jobs)} | mode: {args.mode} | workers: {args.workers} | "
          f"fracs: {fracs} -> slots {off}..{off + len(fracs) - 1}")

    t_start, done, allres = time.time(), 0, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_file, j) for j in jobs]
        for f in as_completed(futs):
            res = f.result()
            allres += res
            done += len(res)
            el = time.time() - t_start
            print(f"  {done}/{len(man)} episodes | {el/60:.1f} min | "
                  f"{done/max(el,1e-6):.2f} ep/s | fail so far: {sum(r[1]=='fail' for r in allres)}",
                  flush=True)
    st = pd.DataFrame(allres, columns=["episode_index", "status", "error"])
    st.to_parquet(f"{re_dir}/data/extract_status_cosmos{'' if off == 0 else f'_slots{off}'}.parquet", index=False)
    print("\n状态统计:", st["status"].value_counts().to_dict())
    if (st["status"] == "fail").any():
        print("失败示例:\n" + st[st["status"] == "fail"].head(5).to_string())
    if off == 0:
        make_preview(out_dir, man["episode_index"].astype(int).tolist(),
                     f"{re_dir}/data/frames_preview_cosmos.jpg")


if __name__ == "__main__":
    main()
