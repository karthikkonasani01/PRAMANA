// Run in a browser tab opened at https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html (same origin).
// 1) paste the state maps:  window.MRF / window.MT1 = Int8Array of state index per cell (-1 = none), built by
//    scripts/browser/build_cell_state_map.py (run-length encoded in data/external/imd_gridded/cell_state_map.json)
// 2) for each year Y: await proc2(Y)  -> window.ALL[Y] (compact state rows), window.FILES[Y] (bytes + SHA-256)
// Raw files: rainfall.php (rain=Y) -> Rainfall/indY_rfp25.grd, 135x129 float32 per day, lon fastest, -999 missing;
//            maxtemp.php (maxtemp=Y) -> Maxtemp/MaxT_Y.GRD, 31x31 float32 per day, lon fastest, 99.9 missing.
window.mon=(y,d)=>{const L=[31,(y%4==0&&(y%100!=0||y%400==0))?29:28,31,30,31,30,31,31,30,31,30,31];let m=0;while(d>=L[m]){d-=L[m];m++;}return m;};
window.sha=async b=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',b))].map(x=>x.toString(16).padStart(2,'0')).join('');
window.proc=async(Y)=>{
const rb=await (await fetch('rainfall.php',{method:'POST',body:new URLSearchParams({rain:String(Y)})})).arrayBuffer();
const tb=await (await fetch('maxtemp.php',{method:'POST',body:new URLSearchParams({maxtemp:String(Y)})})).arrayBuffer();
const R=new Float32Array(rb),T=new Float32Array(tb); const nd=R.length/17415; const ndt=T.length/961;
const S=32, z=()=>new Float64Array(S);
const acc={rJFM:z(),rMAM:z(),rJJAS:z(),rOND:z(),rANN:z(),ds:z(),rd:z(),nR:z(),tJJAS:z(),tFM:z(),h35:z(),h34:z(),h40:z(),nT:z(),missR:z()};
const MD=[];for(let d=0;d<nd;d++)MD.push(window.mon(Y,d));
for(let c=0;c<17415;c++){const s=window.MRF[c]; if(s<0)continue; if(R[c]<-1){acc.missR[s]++;continue;}
 let run=0,mx=0,rd=0,a=[0,0,0,0,0];
 for(let d=0;d<nd;d++){let v=R[d*17415+c]; if(v<0)v=0; const m=MD[d]; a[4]+=v; if(m<=2)a[0]+=v; else if(m<=4)a[1]+=v; else if(m<=8)a[2]+=v; else a[3]+=v;
  if(m>=5&&m<=8){ if(v<2.5){run++; if(run>mx)mx=run;} else {run=0; rd++;} } }
 acc.rJFM[s]+=a[0];acc.rMAM[s]+=a[1];acc.rJJAS[s]+=a[2];acc.rOND[s]+=a[3];acc.rANN[s]+=a[4];acc.ds[s]+=mx;acc.rd[s]+=rd;acc.nR[s]++;}
const MT=[];for(let d=0;d<ndt;d++)MT.push(window.mon(Y,d));
for(let c=0;c<961;c++){const s=window.MT1[c]; if(s<0)continue; if(!(T[c]<90&&T[c]>-50))continue;
 let tj=0,nj=0,tf=0,nf=0,h35=0,h34=0,h40=0;
 for(let d=0;d<ndt;d++){const v=T[d*961+c]; if(!(v<90&&v>-50))continue; const m=MT[d];
  if(m>=5&&m<=8){tj+=v;nj++; if(v>=35)h35++;} if(m==1||m==2){tf+=v;nf++; if(v>=34)h34++;} if(m>=2&&m<=4&&v>=40)h40++;}
 acc.tJJAS[s]+=tj/nj;acc.tFM[s]+=tf/nf;acc.h35[s]+=h35;acc.h34[s]+=h34;acc.h40[s]+=h40;acc.nT[s]++;}
const rows=[];for(let s=0;s<S;s++){const n=acc.nR[s],m=acc.nT[s];const f=(x,k)=>x.toFixed(k);
 rows.push([Y,s, n?f(acc.rJFM[s]/n,1):'',n?f(acc.rMAM[s]/n,1):'',n?f(acc.rJJAS[s]/n,1):'',n?f(acc.rOND[s]/n,1):'',n?f(acc.rANN[s]/n,1):'',n?f(acc.ds[s]/n,1):'',n?f(acc.rd[s]/n,1):'',n,
  m?f(acc.tJJAS[s]/m,2):'',m?f(acc.tFM[s]/m,2):'',m?f(acc.h35[s]/m,1):'',m?f(acc.h34[s]/m,1):'',m?f(acc.h40[s]/m,1):'',m].join(','));}
return {Y,nd,ndt,shaR:await window.sha(rb),shaT:await window.sha(tb),bytesR:rb.byteLength,bytesT:tb.byteLength,csv:rows.join(';')};};
// note: the "rMAM" accumulator holds April-May only (January-March is rJFM); scripts/39 calls it AM.
window.ALL={};window.FILES={};
window.proc2=async(Y)=>{const o=await window.proc(Y);
 window.FILES[Y]=[Y,o.nd,o.ndt,o.bytesR,o.bytesT,o.shaR,o.shaT].join(',');
 window.ALL[Y]=o.csv.split(';').map(r=>{const a=r.split(',');const n=x=>x===''?'':x;const i=v=>v===''?'':String(Math.round(+v));return [a[0],a[1],i(a[2]),i(a[3]),i(a[4]),i(a[5]),n(a[7]),n(a[8]),n(a[10]),n(a[11]),n(a[12]),n(a[13]),n(a[14])].join(',')}).join('\n');
 return Y;};
// compact line per year (as stored in data/external/imd_gridded/imd_gridded_state_year_compact.txt):
//   Y|<state0 fields>;<state1 fields>;...  fields = JFM,AM,JJAS,OND,dry_spell,rainy_days,tmax_jjas,tmax_fm,hd35,hd34,hd40
// (temperatures and heat days with 1 decimal); each line was transferred with its SHA-256 and checked.
