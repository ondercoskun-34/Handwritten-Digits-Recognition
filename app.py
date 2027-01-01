from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from tensorflow import keras

root = Path(__file__).parent  # Proje klasörü
st.set_page_config(page_title="DigitInk · Handwritten digits", page_icon="✎", layout="wide")
st.markdown("""<style>
header[data-testid="stHeader"]{display:none}
.stMainBlockContainer{padding:0 12px!important;max-width:1110px}
iframe{display:block;border:0}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return keras.models.load_model(root/'model.keras', compile=False)  # CNN'i yükle

@st.cache_resource
def drawing_ui():
    folder = TemporaryDirectory(prefix="digitink_")  # Arayüz için geçici klasör
    page = Path(folder.name) / "index.html"
    page.write_text(r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:#101e35;font:16px Arial,sans-serif}main{padding:26px 12px 18px}
header,footer,.row,.brand,.actions,.match{display:flex;align-items:center;justify-content:space-between;gap:12px}
.brand{font-size:24px;letter-spacing:-1px;font-weight:800;gap:10px}.logo{background:#12233e;border-radius:12px;padding:6px;width:39px;height:39px}
small,.tag,label{font:700 12px 'Courier New',monospace;letter-spacing:1.2px;text-transform:uppercase}
.tag{color:#106356;border:1px solid #b0dbcf;background:#ddf6ea;padding:9px 13px;border-radius:22px}.tag:before{content:"";background:#0d8866;width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:8px}
h1{font-size:clamp(34px,4.6vw,54px);letter-spacing:-.055em;margin:30px 0 7px;line-height:1.03}em{font-style:normal;color:#087564}
p{margin:0;color:#53647b;line-height:1.5}.columns{display:grid;grid-template-columns:1.12fr 1fr;gap:20px;margin-top:24px}
section{border-radius:24px;padding:24px;box-shadow:0 8px 26px #12233e09;background:white;border:1px solid #dce4eb;min-width:0}
.dark{background:#10213a;border-color:#10213a;color:white}h2{font-size:21px;letter-spacing:-.6px;margin:0;display:flex;align-items:center;gap:11px}
h2 small{color:#097565}.dark h2 small{color:#adf279}
button{cursor:pointer;font:bold 15px Arial;border:none;border-radius:12px;background:transparent;color:inherit;min-height:42px}
button:hover{filter:brightness(.94)}button:focus-visible{outline:3px solid #ffa339;outline-offset:2px}button:disabled{opacity:.58;cursor:default}
#demo{color:#c1f69b;font-size:14px;padding:0 3px}
.surface{background:radial-gradient(#56708b80 1px,transparent 1.4px) center / 19px 19px,#172e4b;border:1px solid #37506d;border-radius:16px;margin:14px 0 18px;position:relative;text-align:center;overflow:hidden}
canvas{display:block;margin:auto}#ink{width:min(100%,310px);height:auto;touch-action:none;cursor:crosshair;position:relative;z-index:2}
#guide{position:absolute;inset:0;display:grid;place-content:center;color:#c6d6ea;font-size:16px;gap:14px;pointer-events:none}
#guide svg{margin:auto}.actions button{height:52px}.actions #clear{border:1px solid #576b85;width:29%}#go{flex:1;color:#10213a;background:#b2f477;font-size:17px}#go span{margin-left:14px;font-size:21px}
#panel{display:flex;flex-direction:column}#panel .row{min-height:42px}.badge{font-size:12px;color:#52657a;font-weight:700;border-radius:8px;background:#edf2f6;padding:6px 10px}
.match{margin:14px 0 20px;padding:20px;background:linear-gradient(115deg,#e9f8f4,#eff5fa);border-radius:16px;min-height:170px}
label{color:#47647a;display:block}#number{font-size:88px;line-height:1.04;font-weight:bold;letter-spacing:-5px;color:#096d5e}
#score{font-size:15px;font-weight:bold;color:#195849}#pixels{width:100px;height:100px;margin-bottom:10px}.preview{text-align:center}.preview label{font-size:11px}
.rank{display:grid;grid-template-columns:26px 1fr 65px;gap:12px;align-items:center;margin-top:12px;text-align:right;font-size:15px;font-variant-numeric:tabular-nums}
.rank b{background:#edf2f6;border-radius:7px;text-align:center;line-height:26px}.track{background:#e8eef3;border-radius:6px;overflow:hidden;height:9px}.bar{background:#7894ad;width:0;height:100%;transition:width .35s}.rank:first-child .bar{background:#088372}
#hint{font-size:14px;padding-top:14px;margin-top:auto}footer{font-size:13px;color:#54657a;margin:20px 2px 0;flex-wrap:wrap}
@media(max-width:740px){main{padding:15px 0}.columns{grid-template-columns:1fr;gap:12px;margin-top:16px}section{padding:16px}h1{margin-top:23px}.tag{font-size:10px;letter-spacing:.6px}h2{font-size:18px}#ink{width:min(100%,260px)}.match{padding:16px}.brand{font-size:21px}footer{gap:6px}#number{font-size:72px}}
#ink{width:100%;height:310px}@media(max-width:740px){#ink{height:260px}}#go:disabled{opacity:1;background:#b2f477;color:#10213a}#go:disabled:hover{filter:none}</style>
<main>
<header><div class="brand"><svg class="logo" viewBox="0 0 32 32"><path d="M4 22Q20 -5 24 6T9 24Q6 16 18 19T29 14" stroke="#b2f477" stroke-width="3.4" fill="none" stroke-linecap="round"/></svg>DigitInk</div><div class="tag">CNN · 10 classes</div></header>
<h1>Draw a digit. <em>See what AI sees.</em></h1>
<p>Write a single digit from 0 to 9. The model reads your strokes as an 8 × 8 image.</p>
<div class="columns">
<section class="dark"><div class="row"><h2><small>01</small>Drawing pad</h2><button id="demo">Try a sample</button></div>
<div class="surface"><div id="guide"><svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#b2f477" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15L16 3Q17 2 18 3L21 6Q22 7 21 8L9 20L3 21Z M14 5L19 10 M4 15L9 20"/></svg>Draw here with a mouse or finger</div><canvas id="ink" width="400" height="400" aria-label="Digit drawing area"></canvas></div>
<div class="actions"><button id="clear">↺ Clear</button><button id="go" disabled>Recognize digit <span>→</span></button></div></section>
<section id="panel"><div class="row"><h2><small>02</small>Prediction</h2><div class="badge" id="state">Waiting</div></div>
<div class="match"><div aria-live="polite"><label>Best match</label><div id="number">–</div><div id="score">No prediction yet</div></div><div class="preview"><canvas id="pixels" width="120" height="120"></canvas><label>Model input</label></div></div>
<label>Top 3 predictions</label><div id="ranks"></div>
<p id="hint">Use bold, centered strokes. Clear the pad to start a new digit.</p></section></div>
<footer><span>Designed by <b>Önder Coşkun</b> · Data Scientist</span><span>Scikit-learn Digits &nbsp; / &nbsp; Convolutional Neural Network</span></footer></main>
<script>
const $=id=>document.getElementById(id), ink=$('ink'),ctx=ink.getContext('2d'),pad=ink.parentElement, pix=$('pixels').getContext('2d');
let active=false, last=null, pending=null, input=[], sample=0, timer;
const send=(type,extra={})=>parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*');
function resize(){send('setFrameHeight',{height:document.querySelector('main').offsetHeight+2})}
new ResizeObserver(resize).observe(document.querySelector('main'));
function ranking(scores){
 const top=scores?scores.map((s,i)=>[i,s]).sort((a,b)=>b[1]-a[1]).slice(0,3):Array(3).fill(['–',0]);
 $('ranks').innerHTML=top.map(([i,s])=>'<div class="rank"><b>'+i+'</b><div class="track"><div class="bar" style="width:'+100*s+'%"></div></div><strong>'+(scores?(s*100).toFixed(1)+'%':'—')+'</strong></div>').join('');
}
function reset(){
 clearTimeout(timer);pending=null;$('number').textContent='–';$('score').textContent='No prediction yet';ranking(null);
 $('go').disabled=true;$('state').textContent='Waiting';$('hint').textContent='Use bold, centered strokes. Clear the pad to start a new digit.';
}
function preview(){
 for(let i=0;i<64;i++){pix.fillStyle='rgb('+(208-194*input[i])+','+(225-148*input[i])+','+(229-152*input[i])+')';pix.fillRect(i%8*15,Math.floor(i/8)*15,13,13)}
}
function clearPad(){reset();ink.width=Math.round(400*ink.clientWidth/ink.clientHeight);input=Array(64).fill(0);preview();$('guide').style.display='grid'}
$('clear').onclick=clearPad;clearPad();
function preprocess(){
 const rgba=ctx.getImageData(0,0,ink.width,400).data;
 let x0=ink.width,y0=400,x1=0,y1=0;
 for(let i=0;i<ink.width*400;i++)if(rgba[4*i+3]>40){let x=i%ink.width,y=Math.floor(i/ink.width);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
 let w=x1-x0+1,h=y1-y0+1;
 if(Math.max(w,h)<52){$('hint').textContent='Draw a larger digit, then try again.';return}
 const tmp=document.createElement('canvas');tmp.width=tmp.height=80;
 const t=tmp.getContext('2d'),nw=Math.min(62,Math.max(19,w/h*78));
 t.drawImage(ink,x0,y0,w,h,40-nw/2,1,nw,78);
 const a=t.getImageData(0,0,80,80).data;input=Array(64).fill(0);
 for(let i=0;i<6400;i++)input[Math.floor(i/800)*8+Math.floor(i%80/10)]+=a[4*i+3]/25500;
 input=input.map(v=>Math.min(1,v*1.18));preview();$('go').disabled=false;$('state').textContent='Ready';
}
function stroke(x,y){
 ctx.beginPath();ctx.strokeStyle='white';ctx.lineCap='round';ctx.lineWidth=41;
 ctx.moveTo(...(last||[x,y]));ctx.lineTo(x,y);ctx.stroke();last=[x,y]
}
function move(e){let b=ink.getBoundingClientRect();stroke((e.clientX-b.left)*ink.width/b.width,(e.clientY-b.top)*400/b.height)}
pad.style.touchAction='none';pad.style.cursor='crosshair';
pad.onpointerdown=e=>{if(active)return;if($('guide').style.display==='grid')clearPad();active=true;pad.setPointerCapture(e.pointerId);reset();$('guide').style.display='none';last=null;move(e)};
pad.onpointermove=e=>{if(active)move(e)};
pad.onpointerup=pad.onpointercancel=()=>{active=false;preprocess()};
$('demo').onclick=()=>{
 clearPad();$('guide').style.display='none';ctx.strokeStyle='white';ctx.lineCap='round';ctx.lineJoin='round';ctx.lineWidth=42;
 ctx.save();ctx.translate((ink.width-400)/2,0);ctx.stroke(new Path2D(['M115 107 C155 25 333 62 266 167 Q248 195 199 196 C363 177 260 412 96 308','M106 85 Q198 68 303 72 Q218 185 165 331','M249 62 Q107 133 117 274 C127 396 305 336 275 236 Q252 157 121 233'][sample++%3]));ctx.restore();preprocess()
};
$('go').onclick=()=>{
 pending=Date.now();$('go').disabled=true;$('state').textContent='Reading…';
 send('setComponentValue',{value:{id:pending,pixels:input},dataType:'json'});
 timer=setTimeout(()=>{$('go').disabled=false;$('state').textContent='Try again'},20000)
};
addEventListener('message',e=>{
 if(e.source!==parent||e.data.type!=='streamlit:render')return;
 const r=e.data.args.result;if(!r||r.id!==pending)return;
 clearTimeout(timer);pending=null;const best=Math.max(...r.scores);
 $('number').textContent=r.scores.indexOf(best);$('score').textContent=(best*100).toFixed(1)+'% confidence';
 $('state').textContent='Complete';ranking(r.scores);$('hint').textContent=best<.75?'Uncertain result. Try drawing the digit again.':'Confidence is the model’s estimate. Handwriting styles can affect the result.';
 if(innerWidth<=740)$('panel').scrollIntoView({behavior:'smooth',block:'nearest'})
});
send('componentReady',{apiVersion:1});resize()
</script></html>
""", encoding="utf-8")
    return folder

ui = drawing_ui()
pad = components.declare_component("digitink", path=ui.name)  # Çizim alanı
request = pad(result=st.session_state.get('answer'), key='pad', default=None)
if request and request['id'] != st.session_state.get('answer',{}).get('id'):
    x = np.array(request['pixels'],dtype='float32').reshape(1,8,8,1)  # Normalize pikseller
    scores = load_model()(x, training=False).numpy()[0]  # Sınıf olasılıkları
    st.session_state.answer = dict(id=request['id'], scores=scores.tolist())
    st.rerun()
