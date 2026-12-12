// Only display-band midpoints leave the Python view. A missing year always breaks a line.
export default function({parentElement, data, setTriggerValue}) {
  const host = parentElement.querySelector('#firm-root');
  if (!host || !data) return;
  const el = (tag, css='', txt='') => {
    const n=document.createElement(tag); n.className=css; n.textContent=txt; return n;
  };
  const years=data.years, count=years.length;
  let current = Number(host.dataset.metric || 0), period = years.indexOf(data.year);
  if (period < 0) period=count-1;
  const active = data.own[current] ?? data.own[0];
  if (!active || !count) return;
  const color='#007C73', navy='#4567A2', dim='#536B7D';
  const intervals=v => v==null?'暂无':(v-5)+'–'+(v+5);
  const pretty=v=>v==null?'暂无分位':v===95?'行业前 10%':v===5?'行业末 10%':'第 '+intervals(v)+' 分位';
  const svg=(w,h)=> {
    const n=document.createElementNS('http://www.w3.org/2000/svg','svg');
    n.setAttribute('viewBox','0 0 '+w+' '+h);n.setAttribute('aria-hidden','true');
    n.setAttribute('width','100%'); n.setAttribute('height',h);return n;
  };
  function draw(root,tag,attrs={},text='') {
    const n=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,String(v));
    if(text)n.textContent=text;
    root.appendChild(n);return n;
  }
  const segment=(xs,ys,vs)=>{
    const lines=[];
    vs.forEach((v,i)=>{if(v!=null){if(i===0 || vs[i-1]==null)lines.push([]);lines[lines.length-1].push([xs(i),ys(v)])}});
    return lines;
  };
  const d=pts=>'M'+pts.map(([x,y])=>x+' '+y).join(' L');
  function strokes(root,vs,x,y,ink,small=false,floor=null){
    for(const pts of segment(x,y,vs)){
      if(pts.length>1){
        if(floor!=null)draw(root,'path',{d:d(pts)+' V'+floor+' H'+pts[0][0]+' Z',fill:'url(#sea)'});
        draw(root,'path',{d:d(pts),stroke:ink,fill:'none','stroke-width':small?1.65:2.8,'stroke-linecap':'round','stroke-linejoin':'round'});
      }
      pts.forEach(([cx,cy],i)=>{
        if(small && i<pts.length-1)return;
        draw(root,'circle',{cx,cy,r:small?2.2:3.7,fill:ink,stroke:'white','stroke-width':small?0:1.6})
      })
    }
  }
  host.replaceChildren();
  const main=el('section','main'), side=el('section','side');
  host.append(main,side);
  const top=el('div','top'), name=el('h2'), score=el('strong'), secondary=el('span','peer');
  top.append(name,score,secondary);
  const sub=el('div','sub'), canvas=el('div','chart');
  canvas.tabIndex=0;canvas.setAttribute('role','slider');canvas.setAttribute('aria-label','查看年度分位，使用左右方向键');
  canvas.setAttribute('aria-valuemin',years[0]);canvas.setAttribute('aria-valuemax',years[count-1]);
  const note=el('p','note');
  canvas.setAttribute('aria-label','用左右方向键预览年份，按回车更新诊断与简报');
  main.append(top,sub,canvas,note);
  const menu=el('div','tabs'), table=el('div','table');side.append(menu,table);
  let rowButtons=[],rowValues=[],cursor,ownMark,peerMark,axisLabels=[],x,y;
  const groups=[['核心指标',0,6],['生产力四维',6,10]];
  const headings = groups.map(([t,a,b])=>{
    const h=el('button','group',t);
    h.type='button';h.onclick=()=>{current=a;refresh();};menu.append(h);return h
  });
  const pickYear = el('span','when',data.year+' 分位');menu.append(pickYear);
  function setDate(i){
    const v=data.own[current][i], comp=data.peer?data.other[current][i]:null;
    const year=years[i], label=data.labels[current];
    const sameType=current!==5;
    const description = sameType ? pretty(v) : v==null?'暂无分位':'展示分位 '+intervals(v);
    score.textContent=description;
    name.textContent=label;
    secondary.textContent=data.peer?'对照 '+intervals(comp):'';
    canvas.setAttribute('aria-valuenow',year);
    canvas.setAttribute('aria-valuetext',year+' 年，'+label+'，'+description);
    const diff=v!=null&&i>0&&data.own[current][i-1]!=null?v-data.own[current][i-1]:null;
    const movement=diff==null?'':!diff?'与上年同档':('较上年'+(diff>0?'上升 ':'下降 ')+Math.abs(diff/10)+' 档');
    sub.replaceChildren(el('span','present',year+' 年'));
    if(data.peer) {
      sub.append(el('span','own-key',data.code),el('span','peer-key',data.peer));
    }else if(movement) sub.append(el('span','movement',movement));
    if(current===5)sub.append(el('span','',data.holds[i]===null?'':data.holds[i]?'有连续 12 季持股':'未见连续 12 季持股'));
    pickYear.textContent=year+' 分位';
    rowValues.forEach(([n,k])=>{n.textContent=intervals(data.own[k][i]);});
    if(cursor) {
      cursor.setAttribute('x1',x(i));cursor.setAttribute('x2',x(i));
      for(const [dot,val] of [[ownMark,v],[peerMark,comp]]){
        dot.style.visibility=val==null?'hidden':'visible';
        if(val!=null){dot.setAttribute('cx',x(i));dot.setAttribute('cy',y(val));}
      }
      axisLabels.forEach(([n,j])=>{n.style.fill=j===i?color:dim;n.style.fontWeight=j===i?'700':'400'});
    }
  }
  function graph(){
    const w=Math.round(canvas.getBoundingClientRect().width);
    if(w<80)return;
    const h=w<450?235:282, left=36,right=w-22,top=17,base=h-37;
    const chart=svg(w,h);canvas.replaceChildren(chart);axisLabels=[];
    x=i=>count===1?(right+left)/2:left+(right-left)*i/(count-1);
    y=v=>base-(base-top)*v/100;
    const gradient=draw(draw(chart,'defs'),'linearGradient',{id:'sea',x1:0,x2:0,y1:0,y2:1});
    draw(gradient,'stop',{offset:'0%','stop-color':'#069F8D','stop-opacity':.22});
    draw(gradient,'stop',{offset:'100%','stop-color':'#069F8D','stop-opacity':.009});
    for(const n of [0,25,50,75,100]){
      draw(chart,'line',{x1:left,x2:right,y1:y(n),y2:y(n),stroke:n===50?'#A7BCC2':'#E3E9EB','stroke-dasharray':n===50?'4 4':'none'});
      draw(chart,'text',{x:0,y:y(n)+4,fill:dim,'font-size':12},String(n));
    }
    const gap=Math.ceil(42/Math.max(1,(right-left)/Math.max(1,count-1)));
    years.forEach((year,i)=>{
      if(i!==count-1 && (i%gap!==0||count-1-i<gap))return;
      axisLabels.push([draw(chart,'text',{x:x(i),y:h-9,'text-anchor':'middle',fill:dim,'font-size':12},String(year)),i]);
    });
    if(data.peer)strokes(chart,data.other[current],x,y,navy);
    strokes(chart,data.own[current],x,y,color,false,base);
    cursor=draw(chart,'line',{y1:top,y2:base,stroke:'#618A93','stroke-width':1,'stroke-dasharray':'2 4'});
    const marker=c=>draw(chart,'circle',{r:5.3,fill:'white',stroke:c,'stroke-width':2.8});
    peerMark=marker(navy);ownMark=marker(color);
    if(!data.own[current].some(n=>n!=null)){
      draw(chart,'text',{x:w/2,y:base*.7,'text-anchor':'middle',fill:dim,'font-size':14},'该指标暂无观测');
    }
    setDate(period);
    const index=e=>Math.max(0,Math.min(count-1,Math.round((e.clientX-canvas.getBoundingClientRect().left-left)*(count-1)/(right-left))));
    canvas.onpointermove=e=>setDate(index(e));
    canvas.onpointerleave=()=>setDate(period);
    const commit=i=>{
      if(!data.available.includes(years[i])){setDate(period);return}
      period=i; setDate(period);
      if(years[i]!==data.year){
        host.restoreFocus=canvas.matches(':focus-visible');
        setTriggerValue('select_year',years[i]);
      }
    };
    canvas.onclick=e=>commit(index(e));
    canvas.onblur=()=>setDate(period);
    canvas.onkeydown=e=>{
      const active=years.indexOf(Number(canvas.getAttribute('aria-valuenow')));
      if(e.key==='Enter'||e.key===' '){e.preventDefault();commit(active);return}
      if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
      e.preventDefault();setDate(e.key==='Home'?0:e.key==='End'?count-1:Math.max(0,Math.min(count-1,active+(e.key==='ArrowLeft'?-1:1))));
    }
    if(host.restoreFocus){host.restoreFocus=false;canvas.focus({preventScroll:true})}
  }
  function refresh(focus=false){
    host.dataset.metric=String(current);
    table.replaceChildren();rowButtons=[];rowValues=[];
    const group=current>=6?1:0;
    headings.forEach((n,i)=>n.setAttribute('aria-pressed',String(i===group)));
    for(let k=groups[group][1];k<groups[group][2];k++){
      const row=el('button','item');row.type='button';row.setAttribute('aria-pressed',String(k===current));
      const tag=el('span','metric',data.labels[k]);const num=el('span','num');
      const trace=svg(80,26);strokes(trace,data.own[k],i=>count===1?40:3+74*i/(count-1),v=>23-.2*v,k===current?color:'#89A0AB',true);
      row.append(tag,trace,num);table.append(row);rowValues.push([num,k]);rowButtons.push([row,k]);
      row.onclick=()=>{current=k;refresh(true)};
    }
    if(focus)rowButtons.find(([n,k])=>k===current)[0].focus({preventScroll:true});
    note.textContent=(current===5?'长期持股分位由连续持股情况映射。':'')+'按十分位区间中点绘图，缺失年份留空。'+(data.available.length>1?'点选年份可同步更新诊断与简报。':'');
    graph();
  }
  refresh();
  let width=canvas.clientWidth;
  const observer=new ResizeObserver(()=>{if(canvas.clientWidth!==width){width=canvas.clientWidth;graph()}});
  observer.observe(canvas);
  return ()=>observer.disconnect();
}
