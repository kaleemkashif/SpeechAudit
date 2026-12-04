// Static site. All processing and exports run in this tab.
let all=[],links=[],sources=[],lastReport,previewUrl;
function addBrowserSplit(key,title){
 let box=document.createElement('div');box.className='upload';
 box.innerHTML='<h3>'+title+'</h3><input type="file" multiple accept=".wav,.flac" aria-label="'+title+' files"><input type="file" webkitdirectory multiple aria-label="'+title+' folder"><small>First input selects files, second selects a folder. You can also drop files here.</small><button type="button">Clear</button>';
 let item={key,files:[]};sources.push(item);
 function update(files){
  item.files=Array.from(files).filter(f=>/\.(wav|flac)$/i.test(f.name));
  box.querySelector('small').textContent=item.files.length+' WAV / FLAC files selected · '+(files.length-item.files.length)+' other entries ignored';
 }
 for(let i of box.querySelectorAll('input'))i.onchange=()=>{for(let other of box.querySelectorAll('input'))if(i!==other)other.value='';update(i.files)};
 box.ondragover=e=>e.preventDefault();box.ondrop=e=>{e.preventDefault();for(let i of box.querySelectorAll('input'))i.value='';update(e.dataTransfer.files)};
 box.querySelector('button').onclick=()=>{for(let i of box.querySelectorAll('input'))i.value='';update([])};
 $('splits').append(box)
}
addBrowserSplit('train','Training');addBrowserSplit('dev','Development');addBrowserSplit('eval','Evaluation');
let extra=0;$('add').onclick=()=>addBrowserSplit('extra'+(++extra),'Split '+extra);
function readRate(buf){
 const v=new DataView(buf),tag=i=>String.fromCharCode(...new Uint8Array(buf,i,4));
 if(tag(0)==='fLaC'&&(v.getUint8(4)&127)===0&&buf.byteLength>=42)return v.getUint32(18)>>>12;
 if(tag(0)==='RIFF'&&tag(8)==='WAVE'){
  for(let i=12;i+8<=buf.byteLength;){let size=v.getUint32(i+4,true);if(tag(i)==='fmt '&&size>=16)return v.getUint32(i+12,true);i+=8+size+(size&1)}
 }
 throw Error('Unsupported or invalid WAV/FLAC header')
}
async function inspect(file,split,limit){
 let row={split,path:file.webkitRelativePath||file.name,issues:'',file};
 try{
 if(file.size>64*1024*1024)throw Error('Over 64 MiB · use the desktop engine');
 let buf=await file.arrayBuffer(),sr=readRate(buf);
 if(!(sr>=8000&&sr<=96000))throw Error('Rate outside the quick scan range (8–96 kHz)');
 let digest=await crypto.subtle.digest('SHA-256',buf);
 let ctx=new OfflineAudioContext(1,1,sr),audio=await ctx.decodeAudioData(buf);
 if(audio.sampleRate!==sr||!audio.length)throw Error('Original rate unavailable');
 let channels=Array.from({length:audio.numberOfChannels},(_,i)=>audio.getChannelData(i));
 let peak=0,clip=0,dc=0,energies=[],hop=Math.round(sr*.01);
 for(let x of channels){let sum=0;for(let y of x){if(!Number.isFinite(y))throw Error('Non-finite audio');peak=Math.max(peak,Math.abs(y));if(Math.abs(y)>=.999)clip++;sum+=y}dc=Math.max(dc,Math.abs(sum/x.length))}
 for(let i=0;i<audio.length;i+=hop){let pow=0,end=Math.min(audio.length,i+hop);for(let x of channels)for(let j=i;j<end;j++)pow+=x[j]*x[j];energies.push(pow/((end-i)*channels.length))}
 let ref=energies.reduce((a,b)=>Math.max(a,b),0),th=ref*10**(-3.5),start=energies.findIndex(x=>x>th),end=energies.reverse().findIndex(x=>x>th);
 let lead=start<0?null:start*hop/sr,trail=end<0?null:Math.max(0,audio.length-(energies.length-end)*hop)/sr;
 let flags=[],fraction=clip/(audio.length*channels.length);
 if(peak<.000316)flags.push('Silent or very quiet');if(audio.duration<.2)flags.push('Short');if(dc>.02)flags.push('DC offset');if(fraction>.01)flags.push('Clipping');if(Math.max(lead,trail)>limit)flags.push('Long edge');
 Object.assign(row,{sr,dur:audio.duration,channels:channels.length,peak,dc,clip_frac:fraction,lead,trail,sha_file:Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join(''),issues:flags.join(', ')})
 }catch(e){row.error=e.message;row.issues='Unreadable or unsupported'}
 return row
}
function summarize(rows,limit){
 let splits={},rates={},edges={},charts={},map=new Map(),checks=[],allRates=new Set();
 let add=(id,title,status,summary,data={})=>checks.push({id,title,status,summary,data,lines:[],recommendations:[],tables:[]});
 let invalid=false;
 for(let s of sources.filter(s=>s.files.length)){
  let rs=rows.filter(f=>f.split===s.key),good=rs.filter(f=>!f.error),count={},bad=0,seconds=0,active=0;
  if(!good.length)invalid=true;
  for(let f of good){seconds+=f.dur;count[f.sr]=(count[f.sr]||0)+1;allRates.add(f.sr);if(f.lead!==null){active++;if(Math.max(f.lead,f.trail)>limit)bad++}
   if(!map.has(f.sha_file))map.set(f.sha_file,[]);map.get(f.sha_file).push(f)}
  splits[s.key]={files:rs.length,analyzed:good.length};rates[s.key]={sampling_rates:count,hours:+(seconds/3600).toFixed(5)};
  edges[s.key]={analyzed:active,untrimmed_pct:active?+(bad*100/active).toFixed(2):null};
  charts[s.key+' · Duration (s)']=[['<1',good.filter(f=>f.dur<1).length],['1–5',good.filter(f=>f.dur>=1&&f.dur<5).length],['≥5',good.filter(f=>f.dur>=5).length]]
 }
 let cross=0,within=0;
 for(let g of map.values())if(g.length>1){if(new Set(g.map(f=>f.split)).size>1)cross++;else within++;for(let f of g)f.issues=[f.issues,'Binary duplicate'].filter(Boolean).join(', ')}
 let errors=rows.filter(f=>f.error).length,quality=rows.filter(f=>/Silent|Clipping|Short|DC offset/.test(f.issues)).length;
 add('coverage','Audio coverage',invalid?'ERROR':errors?'WARN':'PASS',errors+' unreadable or unsupported entries.');
 add('sampling_rate','Sampling rate',!allRates.size?'SKIP':allRates.size>1||errors?'WARN':'PASS',allRates.size?'Decoded rates in Hz · '+[...allRates].join(', '):'No usable audio.',{rates});
 add('vad_trim','Edge silence',!Object.values(edges).some(x=>x.analyzed)?'SKIP':Object.values(edges).some(x=>x.untrimmed_pct>5)?'WARN':'NOTE','10 ms energy blocks, 35 dB below the loudest block. Limit '+limit+' s. This estimate cannot establish prior trimming.',edges);
 add('sanity','Signal quality',!allRates.size?'SKIP':quality?'WARN':'PASS',quality+' decoded recordings flagged for level, duration or DC offset.');
 add('duplicates','Binary duplicates',cross?'FAIL':within?'WARN':Object.keys(splits).length<2||invalid?'SKIP':errors?'WARN':'PASS',cross+' cross-split groups and '+within+' within-split groups. SHA-256 compares file bytes only.');
 let overall=['ERROR','FAIL','WARN','PASS','NOTE','SKIP'].find(k=>checks.some(c=>c.status===k));
 return {created:new Date().toISOString(),options:{profile:'Browser quick scan',method:'Peak-relative energy',edge_max:limit},overall,checks,splits,charts}
}
let cycle=0;
function view(id){for(let x of ['setup','busy','results'])$(x).hidden=id!==x;window.scrollTo(0,0)}
async function api(url){
 let p=new URL(url,location.href).searchParams,q=p.get('q').toLowerCase(),split=p.get('split'),offset=Number(p.get('page'))*20;
 let found=all.filter(f=>(!split||split===f.split)&&(p.get('issues')!=='true'||f.issues)&&(f.path+' '+f.issues).toLowerCase().includes(q));
 return {count:found.length,rows:found.slice(offset,offset+20)}
}
function bindDownloads(r){
 for(let link of links)URL.revokeObjectURL(link);links=[];
 let clean=all.map(({file,...fields})=>fields),keys=[...new Set(clean.flatMap(f=>Object.keys(f)))];
 let quote=x=>{let s=String(x??'');if(typeof x==='string'&&/^\s*[=+@-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'};
 let csv=[keys.join(','),...clean.map(f=>keys.map(k=>quote(f[k])).join(','))].join('\r\n');
 let txt=r.options.profile+' · '+r.overall+'\n'+r.checks.map(c=>c.status+' · '+c.title+'\n'+c.summary).join('\n\n');
 let html='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>SpeechAudit</title><style>'+document.querySelector('style').textContent+'button,select{display:none}</style><main><h1>SpeechAudit</h1><p>'+esc(r.created)+'</p>'+$('results').innerHTML.split('<section class="card" id="files">')[0].replaceAll('<details ','<details open ').replaceAll(' hidden=""','')+'</main>';
 for(let [ext,content] of Object.entries({json:JSON.stringify({...r,files:clean},null,2),csv,txt,html})){let a=document.querySelector('a[href="/download/'+ext+'"]'),url=URL.createObjectURL(new Blob([content],{type:'application/octet-stream'}));links.push(url);a.href=url;a.download='SpeechAudit.'+ext}
}
$('form').onsubmit=async e=>{
 e.preventDefault();let n=++cycle,total=sources.reduce((a,s)=>a+s.files.length,0);if(!total)return err(Error('Choose WAV or FLAC recordings first.'));
 $('message').textContent='';all=[];view('busy');let limit=+$('limit').value;
 try{for(let s of sources)for(let f of s.files){if(cycle!==n)return;$('stage').textContent=(all.length+1)+' / '+total+' · '+f.name;$('progress').value=100*all.length/total;let r=await inspect(f,s.key,limit);if(cycle!==n)return;all.push({...r,id:all.length})}
 let report=summarize(all,limit);render(report);bindDownloads(report)}catch(e){view('setup');err(e)}
};
$('cancel').onclick=()=>{cycle++;view('setup')};
$('demo').onclick=()=>{let r=structuredClone(example);all=r.files.map((f,id)=>({...f,id}));delete r.files;render(r);bindDownloads(r)};
