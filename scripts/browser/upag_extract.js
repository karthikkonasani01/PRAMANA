// Run in a tab at https://dash.upag.gov.in/apymajorstates?stateID=0&rtab=APY%20Major%20States&rtype=dashboard
// Calls the dashboard's own Dash callback (the figure behind "APY Major States") with a filter dictionary and decodes
// the bar chart (base64 float64). Metric Yield, unit kg/ha, all states shown ("top" = 0).
const S='?stateID=0&rtab=APY%20Major%20States&rtype=dashboard';
window.figraw=async(crop,season,metric,year)=>{const store={crop,season,metric,uom:"('Ha', 'Tonnes', 'Kg/Ha')",filter:"By Value",year,top:0,yield_top:0};
 const b={output:"..apymajorstates-graph-bar.figure...apymajorstates-graph-source.children..",outputs:[{id:"apymajorstates-graph-bar",property:"figure"},{id:"apymajorstates-graph-source",property:"children"}],inputs:[{id:"url",property:"pathname",value:"/apymajorstates"},{id:"apymajorstates-graph-filters-store",property:"data",value:store},{id:"apymajorstates-body-tab",property:"value",value:"graph"}],changedPropIds:["apymajorstates-graph-filters-store.data"],state:[{id:"url",property:"search",value:S}]};
 const r=await fetch('/_dash-update-component',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});return await r.text();};
window.dec=o=>{if(Array.isArray(o))return o;const b=atob(o.bdata);const u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return Array.from(o.dtype=='f8'?new Float64Array(u.buffer):new Int32Array(u.buffer));};
window.fig=async(c,s,m,y)=>{const t=await window.figraw(c,s,m,y);let j;try{j=JSON.parse(t);}catch(e){return {err:t.slice(0,120)};}const R=j.response;const f=R["apymajorstates-graph-bar"].figure;const d=f.data[0]||{};return {x:d.x||[],y:d.y?window.dec(d.y):[]};};
window.UP={};
(async()=>{for(const c of ["Rice","Wheat","Maize","Jowar","Soybean"])for(const s of ["Kharif","Rabi","Summer","Total"])for(let y=2018;y<=2024;y++){
 const f=await window.fig(c,s,"Yield",y);if(f.err)continue;window.UP[c+'|'+s+'|'+y]=f.x.map((st,i)=>st+':'+Math.round(f.y[i])).join(',');}})();
// stored as data/external/upag/upag_yield_kg_ha.txt: "<crop>|<season>|<year>#State_Name:kg_ha,..." (spaces -> _)
