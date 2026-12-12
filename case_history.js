export default function({parentElement,data,setTriggerValue}){
  const root=parentElement.querySelector('#case-history');
  if(!root || !data)return;
  root.replaceChildren();
  function tag(where,name,cls,txt){
    const e=document.createElement(name);e.className=cls;e.textContent=txt;where.appendChild(e);return e;
  }
  const cap=tag(root,'div','cap','');
  tag(cap,'span','company',data.province+'　'+data.code+'（脱敏）');
  tag(cap,'span','scale','新质生产力行业分位');
  const axis=tag(root,'div','axis','');
  axis.tabIndex=0;axis.setAttribute('role','slider');axis.setAttribute('aria-label','用左右方向键选择年份，按回车更新企业诊断年份');
  axis.setAttribute('aria-valuemin',2015);axis.setAttribute('aria-valuemax',2024);
  const key=tag(root,'div','read',''), date=tag(key,'strong','year',''), notes=tag(key,'span','explain','');
  const extra=tag(root,'div','legend','');
  tag(extra,'span','others','浅色线为其余 '+data.lines.length+' 家样本企业');
  tag(extra,'span','caveat','点选年份可更改诊断年份');
  let pos=data.year-2015;
  const commit=i=>{
    pos=i;
    if (data.year!==2015+i){
      root.restoreFocus=axis.matches(':focus-visible');
      setTriggerValue('select_year',2015+i);
    }
  };
  function paint(){
    const w=axis.clientWidth;
    if(w<110)return;
    const compact=w<380;
    const h=w<430?214:Math.min(294,Math.max(232,Math.round(w*.45)));
    const left=compact?68:82, right=w-17, base=h-34;
    const step=(right-left)/9, x=i=>left+step*i, y=v=>base-(base-12)*v/100;
    const NS='http://www.w3.org/2000/svg', pic=document.createElementNS(NS,'svg');
    pic.setAttribute('width','100%');pic.setAttribute('height',h);pic.setAttribute('aria-hidden','true');
    axis.replaceChildren(pic);
    const draw=(tag,attrs,txt='')=>{
      const n=document.createElementNS(NS,tag);
      for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
      if(txt)n.textContent=txt;pic.append(n);return n
    };
    const path=(values)=>values.reduce((s,v,i)=> {
      if(!i)return 'M'+x(0)+' '+y(v);
      const r=(x(i)-x(i-1))*.37;
      return s+' C'+(x(i-1)+r)+' '+y(values[i-1])+' '+(x(i)-r)+' '+y(v)+' '+x(i)+' '+y(v);
    },'');
    for(const [value,name] of [[90,'行业前 10%'],[50,'中位 50%'],[20,'后 20%']]){
      const cy=y(value);
      draw('line',{x1:left-2,x2:right,y1:cy,y2:cy,stroke:'#e3eaed','stroke-dasharray':'3 4'});
      draw('text',{x:left-(compact?8:12),y:cy+4,'text-anchor':'end',
        'font-size':compact?10.5:12,fill:'#6b808b'},name);
    }
    for(const vals of data.lines)draw('path',{d:path(vals),fill:'none',stroke:'#b1c5ce','stroke-opacity':.24,'stroke-width':.8});
    draw('path',{d:path(data.values),fill:'none',stroke:'#fff','stroke-width':5.8});
    const ink='#0d6e5b';
    draw('path',{d:path(data.values),fill:'none',stroke:ink,'stroke-width':3.2,'stroke-linecap':'round'});
    const guide=draw('line',{y1:7,y2:base+3,stroke:'#366e7e','stroke-dasharray':'2 4'});
    const labels=[];
    data.values.forEach((v,i)=>{
      draw('circle',{cx:x(i),cy:y(v),r:3.6,fill:ink,stroke:'white','stroke-width':1.4});
      labels.push(draw('text',{x:x(i),y:h-8,'text-anchor':'middle','font-size':compact?11:12},String(2015+i)));
    });
    const halo=draw('circle',{r:12,fill:ink,'fill-opacity':.14}),dot=draw('circle',{r:5.3,fill:ink,stroke:'white','stroke-width':2});
    const pad=draw('rect',{height:24,rx:4,fill:'rgba(255,255,255,0.92)'});
    const word=draw('text',{'font-size':compact?12:13,'font-weight':650,'text-anchor':'middle',fill:'#005e54'});
    const yearInterval=step>=39?1:step*3>=34?3:9;
    let active=-1;
    const show=i=>{
      if(i===active)return;
      active=i;
      const v=data.values[i];
      for(const p of [halo,dot]){p.setAttribute('cx',x(i));p.setAttribute('cy',y(v))}
      guide.setAttribute('x1',x(i));guide.setAttribute('x2',x(i));
      word.textContent='第 '+(v-5)+'–'+(v+5)+' 分位';
      const width=Math.ceil(word.getComputedTextLength())+14;
      const bx=Math.min(w-width,Math.max(left-2,x(i)+(i<5?9:-9-width)));
      // Place the label above the highlighted point whenever there is room
      // so the final rising segment remains continuous under the annotation.
      const by=y(v)+(y(v)>=36?-33:9);
      pad.setAttribute('x',bx);pad.setAttribute('y',by);pad.setAttribute('width',width);
      word.setAttribute('x',bx+width/2);word.setAttribute('y',by+16.5);
      date.textContent=(2015+i)+' 年';
      notes.textContent=(data.words[i]===null?'年报缺少评分':data.words[i]?'年报长期表述得分较高':'年报长期表述得分较低')+'，'+(data.held[i]?'有主动基金连续持股满三年。':'未见主动基金连续持股满三年。');
      // Reserve space for the active year even when it falls between printed ticks.
      labels.forEach((n,j)=>{
        const visible=i===j || (j%yearInterval===0 && Math.abs(i-j)*step>=34);
        n.setAttribute('visibility',visible?'visible':'hidden');
        n.setAttribute('fill',i===j?ink:'#526a77');n.setAttribute('font-weight',i===j?700:400);
      });
      axis.setAttribute('aria-valuenow',2015+i);axis.setAttribute('aria-valuetext',date.textContent+'，'+word.textContent+'。'+notes.textContent);
    };
    show(pos);
    const at=e=>Math.max(0,Math.min(9,Math.round(9*(e.clientX-axis.getBoundingClientRect().left-left)/(right-left))));
    axis.onpointermove=e=>show(at(e));axis.onpointerleave=()=>show(pos);
    axis.onclick=e=>{commit(at(e));show(pos)};
    axis.onkeydown=e=>{
      if(e.key==='Enter'||e.key===' '){e.preventDefault();commit(active);return}
      if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
      e.preventDefault();show(e.key==='Home'?0:e.key==='End'?9:Math.max(0,Math.min(9,active+(e.key==='ArrowLeft'?-1:1))))};
    axis.onblur=()=>show(pos);
    if (root.restoreFocus){root.restoreFocus=false;axis.focus({preventScroll:true})}
  }
  paint();let prev=axis.clientWidth;
  const observer=new ResizeObserver(()=>{if(axis.clientWidth!==prev){prev=axis.clientWidth;paint()}});
  observer.observe(axis);return ()=>observer.disconnect()
}
