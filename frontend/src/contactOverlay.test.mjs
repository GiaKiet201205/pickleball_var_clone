import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
import {buildSync} from 'esbuild';
import {resultLandingCalls} from './overlay.mjs';

// Exercise the app's actual canvas entry point, without starting a browser or
// replacing the candidate-visibility logic with a test-only implementation.
const path=fileURLToPath(new URL('./App.jsx',import.meta.url));
const bundle=buildSync({stdin:{contents:readFileSync(path,'utf8')+'\nexport {drawVideoOverlay};',
  resolveDir:dirname(path),sourcefile:path,loader:'jsx'},bundle:true,write:false,platform:'node',
  format:'cjs',define:{'import.meta.env':'{}'}}).outputFiles[0].text;
const app={exports:{}};
new Function('module','exports','require',bundle)(app,app.exports,createRequire(import.meta.url));

test('court stays solid blue during a hold and contacts display IN or OUT only',()=>{
  const previousWindow=globalThis.window;globalThis.window={devicePixelRatio:1};
  try {
    const labels=[],strokes=[],dashes=[];
    const ctx={clearRect(){},save(){},restore(){},beginPath(){},closePath(){},stroke(){strokes.push(this.strokeStyle);},
      setLineDash(values){dashes.push(values);},fill(){},fillRect(){},moveTo(){},lineTo(){},
      measureText(text){return {width:text.length*6};},fillText(text){labels.push(text);},arc(){}};
    const canvas={dataset:{},getBoundingClientRect:()=>({width:1280,height:720}),getContext:()=>ctx};
    const video={videoWidth:1280,videoHeight:720,currentTime:1};
    const corners=[[100,100],[500,100],[500,500],[100,500]];
    for(const held of [false,true])for(const [point,expected] of [[[300,400],'1 — IN'],[[600,400],'2 — OUT']]){
      labels.length=0;strokes.length=0;dashes.length=0;
      const annotation={frame:30,time:1,fps:30,scene_id:2,primary_view:{accepted:true},ball:null,players:[],court_corners:corners,court_held:held};
      const marker={type:'bounce',result_kind:'contact_review_marker',frame:30,t:1,source:'fit',scene_id:2,image_xy:point};
      const calls=resultLandingCalls({annotations:[annotation],contact_markers:[marker]});
      app.exports.drawVideoOverlay(canvas,video,[annotation],1,calls,[marker]);
      assert.equal(strokes[0],'rgba(63,219,255,.9)');
      assert.ok(dashes.every(pattern=>pattern.length===0));
      assert.ok(labels.includes(expected));
      assert.ok(labels.every(label=>!label.includes('CẦN XEM LẠI')));
    }
  } finally {globalThis.window=previousWindow;}
});
