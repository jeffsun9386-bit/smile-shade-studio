const sat=x=>Math.max(0,Math.min(1,x)), ease=x=>sat(x)**2*(3-2*sat(x));
const canvas=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c.getContext('2d',{willReadFrequently:true})};
const load=async url=>{const im=new Image();im.src=url;await im.decode();return im};
let runner;
async function localize(c){
 if(!runner){const {FaceLandmarker,FilesetResolver}=await import('./ai/vision_bundle.mjs');runner=await FaceLandmarker.createFromOptions(await FilesetResolver.forVisionTasks('./ai/wasm'),{baseOptions:{modelAssetPath:'./ai/face.task'},runningMode:'IMAGE',numFaces:2,minFaceDetectionConfidence:.32})}
 const faces=runner.detect(c).faceLandmarks;if(faces.length!==1)throw new Error(faces.length?'照片裡不只一張臉，請換成單人照。':'看不清楚整張臉，請正對鏡頭，讓眼睛和下巴都入鏡。');
 const L=faces[0],p=[78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95].map(i=>[L[i].x*c.width,L[i].y*c.height]);
 p.oval=[Math.min(...L.map(e=>e.x)),Math.min(...L.map(e=>e.y)),Math.max(...L.map(e=>e.x)),Math.max(...L.map(e=>e.y))];const wid=p[10][0]-p[0][0],open=p[15][1]-p[5][1];
 if(wid<43||open<.065*wid||open>.82*wid||Math.abs(p[0][1]-p[10][1])>.5*wid)throw new Error('請靠近一點、頭擺正，微笑露出上排牙齒。');return p;
}
function smooth(a,w,h,r){const b=new Float32Array(a.length),o=b.slice();for(let y=0;y<h;y++){let s=0;for(let x=-r;x<w;x++){const i=y*w+x;if(x+r<w)s+=a[i+r];if(x>r)s-=a[i-r-1];if(x>=0)b[i]=s/(2*r+1)}}for(let x=0;x<w;x++){let s=0;for(let y=-r;y<h;y++){const i=y*w+x;if(y+r<h)s+=b[i+w*r];if(y>r)s-=b[i-w*(r+1)];if(y>=0)o[i]=s/(2*r+1)}}return o}
function segment(src,P,approx){
 const {width:w,height:h,data:d}=src,mouth=canvas(w,h);// In a tight crop the outer crowns touch the image edges. Do not fade them as if they were mouth corners.
 const span=(P[10][0]-P[0][0])/w,tight=approx?ease((span-.68)/.28):0;
 const arch=approx?(1-tight):0;
 mouth.beginPath();P.forEach(([x,y])=>{
  const side=Math.min(1,Math.abs(x/w-.5)*3.15);
  mouth.lineTo(x+(x-w/2)*(.084+.19*tight+.10*arch),y+(y-h/2)*(.05+tight*(y<h/2?.74:.16)+arch*(y<h/2?.24:0))-arch*h*.13*side*side);
 });mouth.closePath();mouth.fill();const alpha=mouth.getImageData(0,0,w,h).data;
 const boundary=smooth(Float32Array.from({length:w*h},(_,i)=>alpha[i*4+3]/255),w,h,Math.max(1,Math.round(w*.008)));
 const a=new Float32Array(w*h),ys=[],reds=[],excess=[];let n=0,mono=0;
 for(let i=0;i<a.length;i++)if(alpha[i*4+3]>155){n++;let k=i*4,r=d[k],g=d[k+1],b=d[k+2];if(Math.max(r,g,b)-Math.min(r,g,b)<5)mono++;if(g>64&&r-g<51&&r-2*g+b<31&&g-b>-15){ys.push(g);reds.push(r-g);excess.push(r-2*g+b)}}
 if(ys.length<n*.15||ys.length<130||mono>.84*n)return null;
 const pct=(x,f)=>x.sort((a,b)=>a-b)[Math.floor(f*x.length)],peak=pct(ys,.78),rc=pct(reds,.46);if(peak<82||rc>46)return null;
 // Indoor light shifts the whole smile. Estimate the shift from the candidate enamel, not from pixels outside the lips.
 const bias=ease((rc-16)/15),ex=pct(excess,.48),maxRG=Math.min(39+14*bias,rc+28-12*bias),maxEX=18+bias*Math.max(0,Math.min(18,ex+1));
 let l=0,rgt=0,total=0;for(let i=0;i<a.length;i++){
  const k=4*i;if(!alpha[k+3])continue;const r=d[k],g=d[k+1],b=d[k+2];
  const color=ease((maxRG-(r-g))/12)*ease((maxEX-(r-2*g+b))/14)*ease((77+16*bias-r+b)/24)*ease((38-b+g)/25);
  const lum=ease((g-peak*.27)/(peak*.34));a[i]=color*lum*alpha[k+3]/255;
 }
 const radius=Math.max(1,Math.round(w/198)),field=smooth(a,w,h,radius),soft=smooth(field,w,h,radius);const mask=new Float32Array(w*h);
 for(let i=0;i<a.length;i++){
  const edge=Math.min(i%w,w-i%w)/w,core=tight+(1-tight)*ease((edge-.133)/.066),v=ease((soft[i]-.055)/.73)*Math.min(1,field[i]*1.8)*ease(boundary[i]/.75)*core;
  mask[i]=v;total+=v;if(i%w<w/2)l+=v;else rgt+=v;
 }
 // Suppress isolated bright reflections disconnected from a crown.
 const seen=new Uint8Array(mask.length);for(let i=0;i<mask.length;i++)if(!seen[i]&&mask[i]>.06){let q=[i];seen[i]=1;let weight=0;for(let k=0;k<q.length;k++){const j=q[k];weight+=mask[j];for(const x of [j-w,j-1,j+1,j+w])if(!seen[x]&&mask[x]>.06){seen[x]=1;q.push(x)}}if(weight<.013*n)for(const j of q)mask[j]=0}
 // Roll off the effect inside shadow at the corners, over several pixels.
 const local=smooth(mask,w,h,Math.round(.023*w)),Y=smooth(Float32Array.from(mask,(_,i)=>d[4*i+1]),w,h,Math.round(.017*w));
 for(let i=0;i<mask.length;i++)if(mask[i]){
   const edge=Math.min(i%w,w-i%w)/w,side=ease((.29-edge)/.11)*(1-.9*tight);
   const keep=ease((local[i]-.08)/.27)*ease((Y[i]/peak-.29)/.29);
   mask[i]*=(1-side+side*keep)*ease(mask[i]/.16);
 }
 l=rgt=0;for(let i=0;i<mask.length;i++)if(i%w<w/2)l+=mask[i];else rgt+=mask[i];
 return l+rgt<n*.145||Math.min(l,rgt)<.1*(l+rgt)?null:mask;
}
async function decodePhoto(file){
 let u=URL.createObjectURL(file);try{return await load(u)}catch{}finally{URL.revokeObjectURL(u)}
 try{if(typeof createImageBitmap==='function')return await createImageBitmap(file,{imageOrientation:'from-image'})}catch{}
 const magic=String.fromCharCode(...new Uint8Array(await file.slice(0,32).arrayBuffer()));
 if(/hei[cf]|mif1|hevx|heix/i.test(file.type+file.name+magic)){
  try{const {heicTo}=await import('./ai/heic.js');const jpg=await heicTo({blob:file,type:'image/jpeg',quality:.94});u=URL.createObjectURL(jpg);try{return await load(u)}finally{URL.revokeObjectURL(u)}}catch{throw new Error('這張 HEIC 無法解碼。可選照片截圖，或直接用示範照試色。')}
 }
 throw new Error('照片無法開啟。請選相簿裡的照片或截圖，也可以用示範照試色。');
}
// Search for a horizontal tooth band bracketed by redder or darker lip tissue.
function scan(ctx){
 const c=ctx.canvas,k=Math.min(1,360/Math.max(c.width,c.height)),w=Math.round(c.width*k),h=Math.round(c.height*k),g=canvas(w,h);g.drawImage(c,0,0,w,h);const d=g.getImageData(0,0,w,h).data;
 const pitch=w+1,maps=[0,1,2].map(()=>new Float32Array(pitch*(h+1)));
 for(let j=0;j<h;j++){let sums=[0,0,0];for(let i=0;i<w;i++){let p=(j*w+i)*4,r=d[p],v=d[p+1],b=d[p+2],ex=r-2*v+b;const score=ease((v-43)/68)*ease((51-r+v)/15)*ease((34-ex)/16)*ease((91-r+b)/31)*ease((41-b+v)/27);sums[0]+=score;sums[1]+=v;sums[2]+=Math.max(-10,Math.min(70,r-v));let pos=(j+1)*pitch+i+1;for(let z=0;z<3;z++)maps[z][pos]=maps[z][pos-pitch]+sums[z]}}
 function mean(m,l,t,r,b){let a=maps[m];return (a[b*pitch+r]-a[t*pitch+r]-a[b*pitch+l]+a[t*pitch+l])/((r-l)*(b-t))}
 let best=null;
 for(let hw=Math.max(8,Math.round(w*.048));hw<.495*w;hw=Math.ceil(hw*1.17)){
  let hh=Math.max(2,Math.round(hw*.185)),step=Math.max(1,Math.round(hh*.55));
  for(let y=3*hh;y<h-3*hh;y+=step)for(let x=hw;x<w-hw;x+=step){let l=x-hw,r=x+hw,t=y-hh,b=y+hh;let mid=mean(0,l,t,r,b);if(mid<.24)continue;
   const contrast=(m)=>mean(m,l,t,r,b)-.5*(mean(m,l,t-2*hh,r,t)+mean(m,l,b,r,b+2*hh));let v=contrast(1),red=-contrast(2),ct=contrast(0);if(v<10||red<5||ct<.14)continue;
   // Require lip-color evidence on both sides, especially if the candidate band is small.
   const up=mean(2,l,t-2*hh,r,t),down=mean(2,l,b,r,b+2*hh),middle=mean(2,l,t,r,b);
   if(hw/w<.22&&(Math.min(up,down)<11||Math.max(up,down)<23||Math.min(up,down)<middle-4||x/w<.18||x/w>.82))continue;
   let merit=(ct+mid*.44)*Math.min(1,red/17)*Math.min(1,v/35)*Math.min(1,(Math.min(up,down)+6)/22)*(hw/w)**.39*(1-.65*Math.abs(x/w-.5)-.37*Math.abs(y/h-.58));
   if(!best||merit>best.merit)best={merit,x,y,hw,hh};
  }
 }
 if(!best||best.merit<.205||best.hw/w<.063)return null;const {x,y,hw,hh}=best;const rx=hw*1.41,ry=hh*1.94;
 return Array.from({length:20},(_,i)=>[Math.max(0,Math.min(w-1,x-rx*Math.cos(Math.PI*i/10)))/k,Math.max(0,Math.min(h-1,y-ry*Math.sin(Math.PI*i/10)))/k]);
}
async function autoMouth(ctx){let alarm;try{const p=await Promise.race([localize(ctx.canvas),new Promise((_,reject)=>alarm=setTimeout(()=>reject(new Error('timeout')),4500))]);return [p,false]}catch(e){if(e.message.includes('不只一張臉'))throw e;let p=scan(ctx);if(!p)throw new Error('照片已開啟，但沒找到露出的牙齒。換張微笑照，或先用示範照試色。');return [p,true]}finally{clearTimeout(alarm)}}

function lighting(src,mask){
 const {width:w,data:d}=src,gray=[0,0],all=[0,0],light=[0,0],teeth=[0,0];let bright=0,clipped=0;
 for(let i=0;i<mask.length;i+=3){const j=i*4,a=+(i%w>=w/2),r=d[j],g=d[j+1],b=d[j+2];
  if(g>35&&g<240){all[a]++;if(Math.max(r,g,b)-Math.min(r,g,b)<6)gray[a]++}
  if(mask[i]>.6){teeth[a]++;light[a]+=g;if(g>222)bright++;if(g>248)clipped++}
 }
 const n=teeth[0]+teeth[1],mono=gray.map((x,i)=>x/Math.max(1,all[i]));
 if(Math.max(...mono)>.46)return '照片部分偏灰，建議換無濾鏡彩照。';
 if(clipped>.08*n||bright>.20*n)return '牙面過亮，白階較難分辨。建議避開強光。';
 if(teeth[0]&&teeth[1]&&Math.abs(light[0]/teeth[0]-light[1]/teeth[1])>27)return '左右亮度不同，建議面向窗戶重拍。';
 return '';
}
// Display cues only. BL: illustrative, NOT measured or manufacturer-specified.
// Natural references B1,A1,B2,A2,A3,A3.5: VU Amsterdam thesis, Table 6.1, five Vitapan guides.
// The order is a preference UI, not a claim of equal or monotone measured L*.
const refs=[[87,0,1],[85,-.25,4],[83,-.5,7],[81,-.5,10],[75.7,-.3,14.1],[78.2,-.2,15.3],[74.8,.1,18.2],[74.2,1.4,18.8],[72,1.9,21.1],[68.4,2.8,23.7]];
function lab(r,g,b){let [x,y,z]=[r,g,b].map(v=>v<=10?v/3294.6:((v/255+.055)/1.055)**2.4),f=n=>n>.008856?Math.cbrt(n):7.787*n+16/116;
 const u=f((.4124564*x+.3575761*y+.1804375*z)/.95047),v=f(.2126729*x+.7151522*y+.072175*z),w=f((.0193339*x+.119192*y+.9503041*z)/1.08883);return [116*v-16,500*(u-v),200*(v-w)]}
const demoPoints=[[248.143310546875, 454.21131134033203], [255.1795196533203, 455.7866668701172], [263.8623046875, 457.5111389160156], [274.6829605102539, 459.4694137573242], [288.74805450439453, 462.28160858154297], [305.73326110839844, 464.37522888183594], [323.58081817626953, 463.07369232177734], [338.3095932006836, 460.8654022216797], [349.74388122558594, 459.06585693359375], [359.1489791870117, 457.90626525878906], [367.18971252441406, 457.10269927978516], [357.3862075805664, 466.54701232910156], [349.3162536621094, 473.2931137084961], [338.0681610107422, 479.36668395996094], [323.863525390625, 483.68202209472656], [307.17090606689453, 484.78172302246094], [290.7527160644531, 482.30396270751953], [277.14515686035156, 477.84915924072266], [265.93196868896484, 471.23016357421875], [258.0952453613281, 464.28897857666016]];
function estimate(src,m,hint){
 const {width:w,height:h,data:d}=src,rows=[],side=[[],[]];let hot=0,total=0;
 for(let i=0;i<m.length;i++){
  let x=i%w,y=Math.floor(i/w);if(m[i]<.83||Math.abs(x/w-.5)>.145||y/h>.59||y/h<.27||Math.min(m[i-1],m[i+1],m[i-w],m[i+w])<.72)continue;
  let j=4*i,r=d[j],g=d[j+1],b=d[j+2];total++;if(Math.max(r,g,b)>=249){hot++;continue}
  if(g<78||r-g>43||r-2*g+b>23||g-b< -10)continue;
  rows.push([r,g,b]);side[+(x>=w/2)].push(r-b)
 }
 const mid=a=>a.sort((a,b)=>a-b)[Math.floor(a.length/2)],fail=why=>({index:null,hint:why});
 if(hint)return fail(hint);if(hot>.13*total)return fail('牙面反光，請避開直射光。');
 if(rows.length<80||side.some(a=>a.length<22))return fail('牙面太小，請靠近一點。');
 if(Math.abs(mid(side[0])-mid(side[1]))>13)return fail('兩側光色不同，請面向窗戶重拍。');
 rows.sort((a,b)=>a[1]-b[1]);let core=rows.slice(Math.floor(rows.length*.35),Math.ceil(rows.length*.81));
 const [r,g,b]=[0,1,2].map(k=>mid(core.map(v=>v[k]))),warm=r-b;
 if(g<105||g>231||warm< -4||r-g>39||g-b>46||r-g< -7||warm>74)return fail('光線或色偏太強，建議自然光重拍。');
 if(g<150&&warm>46)return fail('照片偏暗、偏暖。請用自然光重拍。');
 const [L,A,B]=lab(r,g,b);
 if(L<59||L>93||Math.abs(A)>8||B< -2)return fail('照片色偏或明暗不適合，請在自然光下重拍。');
 if(B>27)return fail('照片色偏明顯，請在自然光下重拍。');
 // Downweight exposure on uncalibrated sRGB photos; never force a distant match.
 const ranked=refs.map(([l,a,b],index)=>({index,d:Math.hypot(.35*(L-l),.78*(A-a),B-b)})).sort((a,b)=>a.d-b.d);
 const {index,d:dist}=ranked[0];if(dist>5.8)return fail('超出這組色號的參考範圍，請到診間比色。');
 return {index,near:ranked[1].d-dist<1.25?ranked[1].index:null,hint:'照片未校色，請在診間確認。'};
}
// Tight bounds, with reserve for the hairline and jaw. No facial pixels are synthesized.
function portrait(W,H,oval){
 if(!oval)return [0,0,W,H];
 const [l,t,r,b]=oval,fw=(r-l)*W,fh=(b-t)*H;
 if(fw<40||fh<55||!Number.isFinite(fw+fh))return [0,0,W,H];
 const height=Math.min(H,Math.ceil(fh*1.153)),width=Math.min(W,Math.ceil(Math.max(fw*1.107,height*.845)));
 const x=Math.max(0,Math.min(W-width,Math.round((l+r)*W/2-width/2)));
 const y=Math.max(0,Math.min(H-height,Math.round(t*H-.099*fh)));
 return [x,y,width,height];
}
const demoOval=[0.24819894134998322, 0.31467896699905396, 0.720244288444519, 0.8763977289199829];
export async function prepare(file){
 const sample=!file,image=sample?await load('smile.png'):await decodePhoto(file),k=Math.min(1,1600/Math.max(image.width,image.height)),W=Math.round(image.width*k),H=Math.round(image.height*k);if(Math.min(W,H)<60)throw Error('請選一張清楚的露齒照片。');const original=canvas(W,H);original.drawImage(image,0,0,W,H);if(image.close)image.close();
 let index=null,near=null,close=false,crop;let box,hint='',approx=false,patch,mask,src,weights=[];
 {
 let p;if(sample)p=demoPoints;else [p,approx]=await autoMouth(original);let w=Math.min(W,H*2,Math.round((p[10][0]-p[0][0])*1.58)),h=Math.floor(w/2),x=Math.round(Math.max(0,Math.min(W-w,(p[0][0]+p[10][0]-w)/2))),y=Math.round(Math.max(0,Math.min(H-h,(p[5][1]+p[15][1]-h)/2)));src=original.getImageData(x,y,w,h);mask=segment(src,p.map(([a,b])=>[a-x,b-y]),approx);if(!mask)throw Error('牙面不夠清楚，請換張露齒照，或先用示範照。');hint=lighting(src,mask);({index,near,hint}=estimate(src,mask,hint));close=approx||!sample&&!p.oval;crop=portrait(W,H,sample?demoOval:p.oval);box=[x,y,w,h];patch=canvas(w,h);
 const d=src.data,field=smooth(Float32Array.from(mask,(_,i)=>d[4*i+1]),w,h,Math.max(2,Math.round(w/125)));
 for(let i=0;i<mask.length;i++){if(mask[i]<.003)continue;let j=4*i,r=d[j],g=d[j+1],b=d[j+2],m=mask[i],f=field[i],a=m*(.24+.76*ease((f-43)/108))*(1-.88*ease((g-209)/46)),lift=Math.min(62,Math.max(0,(252-f)*.59))+.42*Math.max(-8,Math.min(8,g-f));const retain=1-.19*ease((Math.abs(Math.floor(i/w)/h-.484)-.045)/.105);weights.push(j,a*lift*retain,a*retain*Math.max(1,Math.min(39,.78*(r-g))),a*retain*Math.max(1,Math.min(36,.86*(g-b))))}
 }
 let [x,y,w,h]=box;const result=patch.createImageData(w,h),cx=x+w/2,cy=y+h/2;
 function draw(c,code,view,blue=false,base=null){let width=view===1||view===2?Math.min(W,Math.round((w*.69)*(view===1?2.25:1.38))):W,height=view===1||view===2?Math.min(H,Math.round(width*(view===1?.74:.52))):H;let left=Math.round(Math.max(0,Math.min(W-width,cx-width/2))),top=Math.round(Math.max(0,Math.min(H-height,cy-height/2)));if(view===0)[left,top,width,height]=crop;if(c.width!==width||c.height!==height){c.width=width;c.height=height}const g=c.getContext('2d');g.drawImage(original.canvas,-left,-top);const anchor=base??index??8; // unknown: neutral preview gain only, never reported as a match
if((code===7||code===anchor)&&!blue)return;
 
 const d=src.data,o=result.data;o.set(d);const diff=anchor-code,span=Math.max(7,anchor),light=diff/span*(1+.042*(anchor-7))+(code===0&&diff>0?.018:0),color=diff>0?Math.min(1,diff/Math.max(3,anchor)):diff/9;
 const family=[0,0,0,0,-1.8,2.2,-2.2,.5,.7,.9],tint=family[code]-family[anchor];
 for(let i=0;i<weights.length;i+=4){let j=weights[i],lift=weights[i+1]*light;for(let z=0;z<3;z++){let v=d[j+z];if(blue){o[j+z]=v+([38,181,133][z]-v)*mask[j/4]*.65;continue}let u=lift+(diff<0?(z===0?1.35:z===2?-1.7:0)*(-diff)*mask[j/4]:0)+tint*(z===0?1:z===2?.6:-.36)*mask[j/4]+(z===0?-weights[i+2]:z===2?weights[i+3]:0)*color,cap=Math.max(1,255-v);if(u>.74*cap)u=cap*(1-.26*Math.exp(-((u/cap)-.74)/.26));o[j+z]=v+u}}
 patch.putImageData(result,0,0);g.drawImage(patch.canvas,x-left,y-top)}
 return {sample,draw,hint,index,near,close,approx,crop,free(){original.canvas.width=1;if(patch)patch.canvas.width=1;}}
}
