"""生成 pilot 人工标注网页 (单个 HTML 文件, 图片内嵌, 下载到笔记本用浏览器打开即可)。
- 盲标: 页面上不显示采集地点、指令、成败, 只显示片段编号和 4 帧。
- 字段和选项与 label_prompt.py 的固定字段一致 (不含 outcome, outcome 用 DROID 自带标签作真值)。
- 标注自动保存在浏览器里; 标完点"导出 CSV", 把 CSV 传回集群 $RE/results/pilot/human/。"""
import base64
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_prompt import CLOSED_FIELDS, SCHEMA  # noqa: E402

RE = os.environ["RE"]
ids = pd.read_parquet(f"{RE}/data/pilot_ids.parquet")
fields = [f for f in CLOSED_FIELDS if f != "outcome"]
options = {f: SCHEMA["properties"][f]["enum"] for f in fields}

HELP = {
    "scene_type": "房间类型。办公室里的茶水间/小厨房选 kitchen。",
    "surface": "机器人主要操作的台面。",
    "lighting": "bright=工作区明亮; moderate=够亮但明显偏暗或有部分阴影; dim=工作区暗, 细节难看清。",
    "lighting_issue": "工作区最主要的光照问题, 没有就选 none。",
    "camera_height": "high=明显俯视台面(约45°以上); level=和台面差不多高或略高; low=低于台面。",
    "robot_base_in_image": "机械臂底座在画面中的位置; 看不到选 not_visible。",
    "clutter": "数第1帧台面上可移动物体(不含机器人和固定家电): clean=0-3, moderate=4-8, cluttered=9+。",
}

clips = []
for i, r in ids.reset_index(drop=True).iterrows():
    e = int(r["episode_index"])
    imgs = []
    for k in range(4):
        with open(f"{RE}/data/frames/{e:06d}/{k}.jpg", "rb") as f:
            imgs.append("data:image/jpeg;base64," + base64.b64encode(f.read()).decode())
    clips.append({"i": i + 1, "ep": e, "imgs": imgs})

payload = json.dumps({"clips": clips, "fields": fields, "options": options, "help": HELP})
html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>RoboEye pilot 人工标注</title>
<style>
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f5f5f4;color:#1c1917}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header input{padding:4px 8px;font-size:14px} header button{padding:6px 12px;font-size:14px;cursor:pointer}
#prog{font-weight:600} .guide{background:#fff;margin:12px 16px;padding:10px 14px;border-radius:8px;font-size:13px;line-height:1.6}
.card{background:#fff;margin:12px 16px;padding:12px;border-radius:8px;border:2px solid transparent}
.card.done{border-color:#16a34a33} .imgs{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
.imgs img{width:100%;cursor:zoom-in;border-radius:4px} .imgs div{font-size:11px;color:#78716c;text-align:center}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:6px 0;font-size:13px}
.row b{width:150px} .row label{background:#f5f5f4;padding:3px 8px;border-radius:12px;cursor:pointer}
.row input:checked+span{font-weight:700;color:#1d4ed8} #zoom{position:fixed;inset:0;background:#000c;display:none;z-index:99;align-items:center;justify-content:center}
#zoom img{max-width:95vw;max-height:95vh}
</style></head><body>
<header><b>RoboEye pilot 人工标注</b> 标注人 <input id="who" placeholder="例如 yifei" size="10">
<span id="prog"></span><button onclick="exportCsv()">导出 CSV</button>
<span style="font-size:12px;color:#78716c">自动保存在本浏览器；换浏览器会丢失，记得导出</span></header>
<div class="guide" id="guide"></div><div id="list"></div>
<div id="zoom" onclick="this.style.display='none'"><img id="zimg"></div>
<script>
const D = __PAYLOAD__;
const who = document.getElementById('who');
who.value = localStorage.getItem('re_who') || '';
who.oninput = () => { localStorage.setItem('re_who', who.value.trim()); render(); };
function key() { return 're_pilot_' + (who.value.trim() || 'anon'); }
function load() { try { return JSON.parse(localStorage.getItem(key()) || '{}'); } catch (e) { return {}; } }
function save(s) { try { localStorage.setItem(key(), JSON.stringify(s)); } catch (e) { alert('保存失败: ' + e); } }
document.getElementById('guide').innerHTML = '<b>说明</b>：每个片段 4 帧按时间顺序（第1帧=开始，第4帧=结束）。只根据画面判断，看不出来就选 unclear。点图片可放大。<br>' +
  D.fields.map(f => '<b>' + f + '</b>：' + D.help[f]).join('<br>');
function render() {
  const s = load(); const L = document.getElementById('list'); L.innerHTML = '';
  D.clips.forEach(c => {
    const a = s[c.ep] || {}; const card = document.createElement('div');
    card.className = 'card' + (D.fields.every(f => a[f]) ? ' done' : '');
    let h = '<div><b>#' + c.i + '</b> <span style="color:#78716c;font-size:12px">episode ' + c.ep + '</span></div><div class="imgs">';
    c.imgs.forEach((u, k) => { h += '<div><img src="' + u + '" onclick="zoom(this.src)"><div>第' + (k + 1) + '帧</div></div>'; });
    h += '</div>';
    D.fields.forEach(f => {
      h += '<div class="row"><b>' + f + '</b>';
      D.options[f].forEach(o => {
        h += '<label><input type="radio" name="' + c.ep + '_' + f + '" value="' + o + '"' + (a[f] === o ? ' checked' : '') +
             ' onchange="setv(' + c.ep + ',\\'' + f + '\\',this.value)" hidden><span>' + o + '</span></label>';
      });
      h += '</div>';
    });
    h += '<div class="row"><b>备注</b><input style="flex:1" value="' + (a.note || '').replace(/"/g, '&quot;') +
         '" onchange="setv(' + c.ep + ',\\'note\\',this.value)"></div>';
    card.innerHTML = h; L.appendChild(card);
  });
  prog();
}
function setv(ep, f, v) {
  if (!who.value.trim()) { alert('请先在顶部填标注人'); render(); return; }
  const s = load(); s[ep] = s[ep] || {}; s[ep][f] = v; save(s); prog();
  const done = D.fields.every(x => s[ep][x]);
  document.querySelectorAll('.card').forEach(cd => { if (cd.innerHTML.includes('episode ' + ep + '<')) cd.classList.toggle('done', done); });
}
function prog() {
  const s = load(); const n = D.clips.filter(c => s[c.ep] && D.fields.every(f => s[c.ep][f])).length;
  document.getElementById('prog').textContent = '已完成 ' + n + ' / ' + D.clips.length;
}
function zoom(u) { document.getElementById('zimg').src = u; document.getElementById('zoom').style.display = 'flex'; }
function exportCsv() {
  const s = load(); const cols = ['episode_index', 'labeler'].concat(D.fields, ['note']);
  const esc = v => '"' + String(v == null ? '' : v).replace(/"/g, '""') + '"';
  const rows = [cols.join(',')];
  D.clips.forEach(c => { const a = s[c.ep] || {}; rows.push([c.ep, who.value.trim()].concat(D.fields.map(f => a[f] || ''), [a.note || '']).map(esc).join(',')); });
  const blob = new Blob([rows.join('\\n')], {type: 'text/csv'});
  const u = URL.createObjectURL(blob); const el = document.createElement('a');
  el.href = u; el.download = 'pilot_labels_' + (who.value.trim() || 'anon') + '.csv'; el.click();
}
render();
</script></body></html>"""
out = f"{RE}/data/label_pilot.html"
with open(out, "w", encoding="utf-8") as f:
    f.write(html.replace("__PAYLOAD__", payload))
print(f"标注页面: {out} | 片段 {len(clips)} 个 | 大小 {os.path.getsize(out)/2**20:.1f} MB")
