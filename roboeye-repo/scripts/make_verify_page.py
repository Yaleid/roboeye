"""光照盲看验证页面 (单个 HTML, 图片内嵌, 下载到电脑用浏览器打开)。
目的: 客观指标说 "最暗" 的片段, 人看起来是不是真的太暗 (还是只是深色台面); 最 "过曝" 的是不是真的过曝。
片段全部来自开发集 data/dev_ids.parquet, 之后光照 prompt 变体就用这批人工答案来评:
  - 开发集里 dark 层 (中间区域最暗 5%) 最多 25 个
  - 开发集里过曝比例 c_sat 最高的 10 个
  - 开发集里 c_p10 在全体中位数附近的 10 个 (对照组)
打乱顺序, 页面上不显示任何指标。每个片段只问光照, 另有一个勾选项 "有大面积深色台面或背景"。
标完点 "导出 CSV", 传回集群 $RE/results/verify/。选中的片段写到 data/verify_light_ids.parquet。"""
import base64
import json
import os

import pandas as pd

RE = os.environ["RE"]
SEED = 5
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")
dev = pd.read_parquet(f"{RE}/data/dev_ids.parquet").merge(obj[["episode_index", "c_p10", "c_sat"]], on="episode_index")
dark = dev[dev["stratum"] == "dark"].sample(frac=1, random_state=SEED).head(25)
rest = dev[~dev["episode_index"].isin(dark["episode_index"])]
sat = rest.sort_values("c_sat", ascending=False).head(10)
med = obj["c_p10"].median()
rest = rest[~rest["episode_index"].isin(sat["episode_index"])]
mid = rest.assign(d=(rest["c_p10"] - med).abs()).sort_values("d").head(10)
sel = pd.concat([dark.assign(group="dark"), sat.assign(group="sat"), mid.assign(group="mid")])
sel = sel.sample(frac=1, random_state=SEED).reset_index(drop=True)
sel[["episode_index", "group", "c_p10", "c_sat"]].to_parquet(f"{RE}/data/verify_light_ids.parquet", index=False)
print(sel["group"].value_counts().to_dict(), "->", f"{RE}/data/verify_light_ids.parquet")

OPTIONS = ["too_dark", "normal", "too_bright_or_glare", "unclear"]
HELP = ("<b>too_dark 太暗</b>：工作区有大块暗区，物体的边缘或颜色看不清。<br>"
        "<b>normal 正常</b>：工作区的物体都看得清楚，包括普通阴影；深色台面或背景、但物体看得清，也算正常。<br>"
        "<b>too_bright_or_glare 过亮或反光</b>：大块发白、过曝或强反光，物体细节被洗掉；白色台面但物体看得清，算正常。<br>"
        "<b>unclear</b>：判断不了。<br>另外：画面里如果有大面积深色台面或深色背景，勾选右边的方框（不管光照选什么）。")
clips = []
for i, r in sel.iterrows():
    e = int(r["episode_index"])
    imgs = []
    for k in range(4):
        with open(f"{RE}/data/frames/{e:06d}/{k}.jpg", "rb") as f:
            imgs.append("data:image/jpeg;base64," + base64.b64encode(f.read()).decode())
    clips.append({"i": i + 1, "ep": e, "imgs": imgs})
payload = json.dumps({"clips": clips, "options": OPTIONS, "help": HELP})

html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>RoboEye 光照验证</title>
<style>
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f5f5f4;color:#1c1917}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header button{padding:6px 12px;font-size:14px;cursor:pointer} #prog{font-weight:600}
.guide{background:#fff;margin:12px 16px;padding:10px 14px;border-radius:8px;font-size:13px;line-height:1.7}
.card{background:#fff;margin:12px 16px;padding:12px;border-radius:8px;border:2px solid transparent}
.card.done{border-color:#16a34a55} .imgs{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
.imgs img{width:100%;cursor:zoom-in;border-radius:4px}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px;font-size:14px}
.row label{background:#f5f5f4;padding:4px 10px;border-radius:12px;cursor:pointer}
.row input:checked+span{font-weight:700;color:#1d4ed8}
#zoom{position:fixed;inset:0;background:#000c;display:none;z-index:99;align-items:center;justify-content:center}
#zoom img{max-width:95vw;max-height:95vh}
</style></head><body>
<header><b>RoboEye 光照盲看验证</b><span id="prog"></span><button onclick="exportCsv()">导出 CSV</button>
<span style="font-size:12px;color:#78716c">自动保存在本浏览器；标完记得导出</span></header>
<div class="guide" id="guide"></div><div id="list"></div>
<div id="zoom" onclick="this.style.display='none'"><img id="zimg"></div>
<script>
const D = __PAYLOAD__;
const KEY = 're_verify_light';
function load(){ try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch(e){ return {}; } }
function save(s){ try { localStorage.setItem(KEY, JSON.stringify(s)); } catch(e){ alert('保存失败: ' + e); } }
document.getElementById('guide').innerHTML = '<b>说明</b>：每个片段 4 帧按时间顺序。只看光照，按下面的标准选。点图片放大。<br>' + D.help;
function render(){
  const s = load(); const L = document.getElementById('list'); L.innerHTML = '';
  let n = 0;
  D.clips.forEach(c => {
    const a = s[c.ep] || {}; if (a.lighting) n++;
    const card = document.createElement('div'); card.className = 'card' + (a.lighting ? ' done' : '');
    let h = '<div><b>#' + c.i + '</b></div><div class="imgs">';
    c.imgs.forEach(u => { h += '<img src="' + u + '" onclick="zoom(this.src)">'; });
    h += '</div><div class="row"><b>光照</b>';
    D.options.forEach(o => { h += '<label><input type="radio" name="l' + c.ep + '" value="' + o + '"' + (a.lighting === o ? ' checked' : '') +
      ' onchange="setv(' + c.ep + ',\\'lighting\\',this.value)"><span>' + o + '</span></label>'; });
    h += '<label style="margin-left:16px"><input type="checkbox"' + (a.dark_surface ? ' checked' : '') +
      ' onchange="setv(' + c.ep + ',\\'dark_surface\\',this.checked)"><span>有大面积深色台面或背景</span></label></div>';
    card.innerHTML = h; L.appendChild(card);
  });
  document.getElementById('prog').textContent = '已标 ' + n + ' / ' + D.clips.length;
}
function setv(ep, k, v){ const s = load(); s[ep] = s[ep] || {}; s[ep][k] = v; save(s); render(); }
function zoom(u){ document.getElementById('zimg').src = u; document.getElementById('zoom').style.display = 'flex'; }
function exportCsv(){
  const s = load(); let t = 'episode_index,lighting,dark_surface\\n';
  D.clips.forEach(c => { const a = s[c.ep] || {}; t += c.ep + ',' + (a.lighting || '') + ',' + (a.dark_surface ? 1 : 0) + '\\n'; });
  const b = new Blob([t], {type: 'text/csv'}); const u = URL.createObjectURL(b);
  const x = document.createElement('a'); x.href = u; x.download = 'verify_light.csv'; x.click();
}
render();
</script></body></html>"""
out = f"{RE}/data/verify_light.html"
with open(out, "w") as f:
    f.write(html.replace("__PAYLOAD__", payload))
print("页面:", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")
