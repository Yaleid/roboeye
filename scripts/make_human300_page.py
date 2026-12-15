"""human300 人工标注页面 (测试集, 最终准确率在这里报告)。
- 片段: data/human300_ids.parquet (300 个, 与 pilot、开发集都不重叠), 打乱后分成 3 页, 每页 100 个,
  这样每个 HTML 约 10MB, 浏览器打开不卡。
- 每个片段 4 帧 (5/35/65/95%), 缩到 512 宽内嵌。页面上不显示任何模型结果 (盲标)。
- 4 个字段: 光照 (两档)、桌面外观、干扰物、放置方式; 每个都有 unclear。判断标准与 prompt / fields_v1.md 一致。
- 进度自动存在浏览器里 (每页单独保存); 标完点 "导出 CSV", 得到 h300_p<页>.csv, 上传到 $RE/results/human300/。
输出: data/human300_p1.html, data/human300_p2.html, data/human300_p3.html"""
import base64
import io
import json
import os

import pandas as pd
from PIL import Image

RE = os.environ["RE"]
SEED = 300
ids = pd.read_parquet(f"{RE}/data/human300_ids.parquet")["episode_index"].astype(int)
order = ids.sample(frac=1, random_state=SEED).tolist()
pages = [order[i:i + 100] for i in range(0, len(order), 100)]

FIELDS = [
    ("lighting", "光照", ["too_dark", "normal", "unclear"],
     "<b>too_dark 太暗</b>：工作区（台面和台面上的物体）有大块暗区，物体的边缘或颜色看不清。"
     "<b>normal 正常</b>：物体都看得清，包括普通阴影；深色台面或深色背景、但物体看得清，也算正常。只看台面和物体，不看墙和远处背景。"),
    ("table_appearance", "桌面外观", ["plain_light", "plain_dark", "textured_or_patterned", "unclear"],
     "看机器人工作的那块台面。<b>plain_light 纯色浅色</b>：白、浅灰，没有明显图案。"
     "<b>plain_dark 纯色深色</b>：黑、深灰、深木色。<b>textured_or_patterned 有纹理或图案</b>：明显的木纹、大理石纹、桌布图案、格子等。"),
    ("distractors", "干扰物", ["few", "some", "many", "unclear"],
     "先找<b>目标物体</b>：第 1 帧和最后一帧相比，位置或状态变了的物体。然后数第 1 帧台面上<b>除目标外</b>的可移动物体："
     "<b>few</b> 0–2 个，<b>some</b> 3–6 个，<b>many</b> 7 个以上。不算机器人、固定家电、墙、柜子和台面本身。"),
    ("target_placement", "放置方式", ["on_surface", "in_container", "elevated", "unclear"],
     "目标物体<b>开始时</b>在哪里：<b>on_surface</b> 直接平放在台面上；<b>in_container</b> 在碗、锅、抽屉、篮子、盒子、水槽等里面；"
     "<b>elevated</b> 在架子上、吊柜里，或叠在别的物体上面。没有明确的目标物体，选 unclear。"),
]


def img_url(e, k):
    im = Image.open(f"{RE}/data/frames/{e:06d}/{k}.jpg").convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


TEMPLATE = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>RoboEye human300 第 __PAGE__ 页</title>
<style>
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f5f5f4;color:#1c1917}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header button{padding:6px 12px;font-size:14px;cursor:pointer} #prog{font-weight:600}
.guide{background:#fff;margin:12px 16px;padding:10px 14px;border-radius:8px;font-size:13px;line-height:1.7}
.card{background:#fff;margin:12px 16px;padding:12px;border-radius:8px;border:2px solid transparent}
.card.done{border-color:#16a34a55} .imgs{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
.imgs img{width:100%;cursor:zoom-in;border-radius:4px}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:6px;font-size:14px}
.row b{width:72px} .row label{background:#f5f5f4;padding:3px 10px;border-radius:12px;cursor:pointer}
.row input:checked+span{font-weight:700;color:#1d4ed8}
#zoom{position:fixed;inset:0;background:#000c;display:none;z-index:99;align-items:center;justify-content:center}
#zoom img{max-width:95vw;max-height:95vh}
</style></head><body>
<header><b>RoboEye human300 · 第 __PAGE__ / 3 页</b><span id="prog"></span><button onclick="exportCsv()">导出 CSV</button>
<span style="font-size:12px;color:#78716c">自动保存在本浏览器；本页标完记得导出</span></header>
<div class="guide" id="guide"></div><div id="list"></div>
<div id="zoom" onclick="this.style.display='none'"><img id="zimg"></div>
<script>
const D = __PAYLOAD__;
const KEY = 're_h300_p' + D.page;
function load(){ try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch(e){ return {}; } }
function save(s){ try { localStorage.setItem(KEY, JSON.stringify(s)); } catch(e){ alert('保存失败: ' + e); } }
let g = '<b>说明</b>：每个片段 4 帧，按时间顺序（第 1 帧 = 开始，第 4 帧 = 结束）。点图片放大。不确定就凭第一印象，实在判断不了选 unclear。<ul>';
D.fields.forEach(f => { g += '<li><b>' + f[1] + '</b>：' + f[3] + '</li>'; });
document.getElementById('guide').innerHTML = g + '</ul>';
function render(){
  const s = load(); const L = document.getElementById('list'); L.innerHTML = ''; let n = 0;
  D.clips.forEach(c => {
    const a = s[c.ep] || {}; const done = D.fields.every(f => a[f[0]]); if (done) n++;
    const card = document.createElement('div'); card.className = 'card' + (done ? ' done' : ''); card.id = 'c' + c.ep;
    let h = '<div><b>#' + c.i + '</b></div><div class="imgs">';
    c.imgs.forEach(u => { h += '<img src="' + u + '" onclick="zoom(this.src)">'; });
    h += '</div>';
    D.fields.forEach(f => {
      h += '<div class="row"><b>' + f[1] + '</b>';
      f[2].forEach(o => { h += '<label><input type="radio" name="' + f[0] + c.ep + '" value="' + o + '"' + (a[f[0]] === o ? ' checked' : '') +
        ' onchange="setv(' + c.ep + ',\\'' + f[0] + '\\',this.value)"><span>' + o + '</span></label>'; });
      h += '</div>';
    });
    card.innerHTML = h; L.appendChild(card);
  });
  document.getElementById('prog').textContent = '已完成 ' + n + ' / ' + D.clips.length;
}
function setv(ep, k, v){ const s = load(); s[ep] = s[ep] || {}; s[ep][k] = v; save(s);
  // 只更新这一张卡片和进度, 不重画整页 (图片多, 整页重画会卡)
  const done = D.fields.every(f => s[ep][f[0]]);
  document.getElementById('c' + ep).className = 'card' + (done ? ' done' : '');
  const n = D.clips.filter(c => s[c.ep] && D.fields.every(f => s[c.ep][f[0]])).length;
  document.getElementById('prog').textContent = '已完成 ' + n + ' / ' + D.clips.length; }
function zoom(u){ document.getElementById('zimg').src = u; document.getElementById('zoom').style.display = 'flex'; }
function exportCsv(){
  const s = load(); let t = 'episode_index,' + D.fields.map(f => f[0]).join(',') + '\\n';
  D.clips.forEach(c => { const a = s[c.ep] || {}; t += c.ep + ',' + D.fields.map(f => a[f[0]] || '').join(',') + '\\n'; });
  const b = new Blob([t], {type: 'text/csv'}); const u = URL.createObjectURL(b);
  const x = document.createElement('a'); x.href = u; x.download = 'h300_p' + D.page + '.csv'; x.click();
}
render();
</script></body></html>"""

for p, eps in enumerate(pages, 1):
    clips = [{"i": (p - 1) * 100 + j + 1, "ep": e, "imgs": [img_url(e, k) for k in range(4)]} for j, e in enumerate(eps)]
    payload = json.dumps({"page": p, "clips": clips, "fields": FIELDS})
    out = f"{RE}/data/human300_p{p}.html"
    with open(out, "w") as f:
        f.write(TEMPLATE.replace("__PAGE__", str(p)).replace("__PAYLOAD__", payload))
    print(f"第 {p} 页: {len(eps)} 个片段 -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
pd.DataFrame({"episode_index": order, "page": [i // 100 + 1 for i in range(len(order))]}) \
    .to_parquet(f"{RE}/data/human300_pages.parquet", index=False)
print("页码对应表: data/human300_pages.parquet")
