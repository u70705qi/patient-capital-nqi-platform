export default function({parentElement, data}) {
  const root = parentElement.querySelector('#factor-figure');
  if (!root || !data) return;
  const {groups, years, rate, axis, grouped, basis, outcome} = data;
  const high=groups[groups.length-1], low=groups[0];
  const teal='#00766c', navy='#173b56', grey='#637e90', rule='#dfe9ec';
  const finite=Number.isFinite;
  const value = n => finite(n) ? n.toFixed(rate?2:4)+(rate?'%':'') : '—';
  const rowName = g => grouped ? g.label : g===high ? '前 20%' : g===low ? '后 20%' : g.label;
  const title = g => (rowName(g)+' '+g.code).trim();
  const maximum=Math.max(...groups.map(g=>g.mean).filter(finite));
  const lead=g=>g.mean===maximum && groups.every(o=>finite(o.mean));
  const ink = g => lead(g)?teal:g===low||g===high?navy:grey;
  const bounded=(v,a,b)=>Math.max(a,Math.min(b,v));
  const state = root.factorState ||= {trends:false, intervals:false, middle:false, combined:false};
  if (!grouped) state.combined=false;
  root.replaceChildren();
  function el(host,name,cls,content) {
    const tag=document.createElement(name);
    tag.className=cls;
    if(content!==undefined) tag.textContent=content;
    host.appendChild(tag);
    return tag;
  }
  const header=el(root,'div','fbar');
  const tabs=el(header,'div','switches');
  tabs.setAttribute('role','tablist');
  tabs.setAttribute('aria-label','图表视图');
  const buttons=['分组对比','年度走势'].map((name,i)=>{
    const button=el(tabs,'button','',name);
    button.type='button';
    button.id='factor-view-'+i;
    button.setAttribute('role','tab');
    button.setAttribute('aria-controls','factor-panel');
    button.onclick=()=>{state.trends=!!i; setup()};
    button.onkeydown=e=>{
      if (!['ArrowRight','ArrowLeft','Home','End'].includes(e.key)) return;
      e.preventDefault();
      const n=e.key==='Home'?0:e.key==='End'?1:1-i;
      buttons[n].focus();
      buttons[n].click();
    };
    return button;
  });
  const settings=el(header,'div','');
  const panel=el(root,'div','');
  panel.id='factor-panel';panel.setAttribute('role','tabpanel');
  const extra=el(panel,'div','line-options');
  const headings=el(panel,'div','plot-head');
  const groupHead=el(headings,'span','',basis);
  el(headings,'span','',outcome);
  const plot=el(panel,'div','plot');
  const readout=el(panel,'div','readout');
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('aria-hidden','true');
  plot.appendChild(svg);
  plot.tabIndex=0;
  plot.setAttribute('role','slider');
  plot.setAttribute('aria-valuemin','1');
  function draw(tag,attrs,content) {
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
    if(content!==undefined) node.textContent=content;
    svg.appendChild(node);
    return node;
  }
  const line=(x1,y1,x2,y2,color=rule,width=1,dash='none')=>draw('line',{x1,y1,x2,y2,stroke:color,'stroke-width':width,'stroke-dasharray':dash});
  const dot=(cx,cy,r,fill,stroke='none',sw=0)=>draw('circle',{cx,cy,r,fill,stroke,'stroke-width':sw});
  const text=(x,y,content,anchor='start',fill=grey,size=13,weight=400)=>draw('text',{
    x,y,'text-anchor':anchor,'dominant-baseline':'central',fill,'font-size':size,'font-weight':weight
  },content);
  function check(host,caption,prop) {
    const label=el(host,'label','');
    const input=el(label,'input','');
    input.type='checkbox';
    input.checked=state[prop];
    el(label,'span','',caption);
    input.onchange=()=>{
      state[prop]=input.checked;
      if(prop==='combined'||prop==='middle') {
        if(input.checked) state[prop==='middle'?'combined':'middle']=false;
        setup();
        const source=prop==='middle'?settings:extra;
        source.querySelector('input')?.focus();
      } else paint();
    };
  }
  function setup() {
    buttons.forEach((b,i)=>{
      b.setAttribute('aria-selected',String(state.trends===!!i));
      b.tabIndex=state.trends===!!i?0:-1;
    });
    panel.setAttribute('aria-labelledby',buttons[Number(state.trends)].id);
    groupHead.textContent=state.trends?'表现年份':basis;
    settings.replaceChildren();extra.replaceChildren();
    if(state.trends) {
      check(settings,grouped?'分档展示':'显示中间组','middle');
      if(grouped) check(extra,'合并持股组，与无长期持股组比较','combined');
    } else check(settings,'显示标准误','intervals');
    paint();
  }
  // A common scale for all rows, with readable ticks even when filtering to one year.
  function scale(nums,steps) {
    const vals=nums.filter(finite);
    if(!vals.length) vals.push(0);
    let a=Math.min(...vals), b=Math.max(...vals);
    const pad=b>a?(b-a)*.115:Math.abs(a)*.1||.1;
    a-=pad;b+=pad;
    const ideal=(b-a)/steps, power=10**Math.floor(Math.log10(ideal));
    const step=[1,2,2.5,5,10].find(v=>v*power>=ideal)*power;
    const digits=Math.max(0,Math.ceil(-Math.log10(step)))+(step/power===2.5?1:0);
    const ticks=[];
    for(let i=Math.ceil(a/step);i<=Math.floor(b/step);i++) {
      const n=+(i*step).toFixed(Math.min(12,digits));
      ticks.push([n,String(n)+(rate?'%':'')]);
    }
    return {map:n=>(n-a)/(b-a),ticks};
  }
  // The focused point can be read by touch, pointer or keyboard.
  function interact(total,vertical,indexAt,show,initial) {
    let selected=initial;
    plot.setAttribute('aria-orientation',vertical?'vertical':'horizontal');
    plot.setAttribute('aria-valuemax',String(total));
    plot.setAttribute('aria-label',basis+'分组，'+outcome+'。'+(vertical?'用上下键查看各组均值、样本量和标准误':'用左右键查看每年的分组均值'));
    const select=i=>{
      plot.setAttribute('aria-valuenow',String((vertical?total-1-i:i)+1));
      plot.setAttribute('aria-valuetext',show(i));
    };
    const index=e=>{
      const b=plot.getBoundingClientRect();
      return bounded(Math.round(indexAt(vertical?e.clientY-b.top:e.clientX-b.left)),0,total-1);
    };
    plot.onpointermove=e=>{if(e.pointerType!=='touch')select(index(e))};
    plot.onpointerleave=()=>select(selected);
    plot.onclick=e=>{selected=index(e);select(selected)};
    plot.onfocus=()=>select(selected);
    plot.onkeydown=e=>{
      const k=e.key;
      if(!['ArrowLeft','ArrowRight','ArrowDown','ArrowUp','Home','End'].includes(k))return;
      e.preventDefault();
      const next=k==='Home'?(vertical?total-1:0):k==='End'?(vertical?0:total-1):
        selected+((vertical?['ArrowUp','ArrowRight']:['ArrowLeft','ArrowDown']).includes(k)?-1:1);
      selected=bounded(next,0,total-1);
      select(selected);
    };
    select(selected);
  }
  function compare(w,h,small) {
    const rows=[...groups].reverse(), interval=state.intervals;
    const left=grouped?(small?72:98):(small?61:101);
    const right=w-(small?67:93);
    const scaleX=scale(rows.flatMap(g=>{
      if(!finite(g.mean))return [];
      const err=interval&&finite(g.se)?g.se:0;
      return [g.mean-err,g.mean+err];
    }),Math.max(2, Math.floor((right-left)/(rate?64:78))));
    const x=v=>left+scaleX.map(v)*(right-left);
    const top=small?22:24, bottom=h-38;
    const gap=(bottom-top)/(rows.length-1);
    const y=i=>top+gap*i;
    for(const [value,word] of scaleX.ticks) {
      const pos=x(value);
      line(pos,top-19,pos,bottom+19,value===0?'#9aafba':'#dfe7ea',1,'2 4');
      text(pos,h-13,word,'middle','#5a7281',small?11:12);
    }
    const emphasis=draw('rect',{x:0,y:0,width:w,height:Math.min(42,gap*.82),rx:3,fill:'#edf7f5',opacity:0});
    rows.forEach((g,i)=>{
      const py=y(i),focus=lead(g)||g===low||g===high,color=ink(g);
      const font=small?12:14;
      text(0,py,rowName(g),'start',focus?color:'#526c7c',font,focus?550:400);
      line(left,py,right,py,'#d9e3e8',1.2);
      text(w-1,py,value(g.mean),'end',focus?color:'#536d80',small?(focus?14:13):(focus?18:16),focus?650:400);
      if(!finite(g.mean))return null;
      const px=x(g.mean);
      if(lead(g)) dot(px,py,small?10:13,'#ccece6');
      if(interval&&finite(g.se)){
        const x1=x(g.mean-g.se),x2=x(g.mean+g.se);
        line(x1,py,x2,py,color,2.1);
        for(const sx of [x1,x2])line(sx,py-5,sx,py+5,color,1.6);
      }
      dot(px,py,interval?3.6:lead(g)?(small?5.8:7):4.7,lead(g)?teal:focus?'white':'#89a3b1',focus&&!lead(g)?navy:'white',focus&&!lead(g)?2:1.2);
    });
    const base=()=>{
      readout.replaceChildren();
      el(readout,'span','',axis);
      el(readout,'span','',interval?'短线为均值 ± 1 个标准误':'点选一组查看样本量');
      emphasis.setAttribute('opacity',0);
    };
    interact(rows.length,true,p=>(p-top)/gap,i=>{
      const g=rows[i];
      emphasis.setAttribute('opacity','.74');
      emphasis.setAttribute('y',y(i)-Number(emphasis.getAttribute('height'))/2);
      readout.replaceChildren();
      el(readout,'b','',title(g));
      el(readout,'span','',g.n.toLocaleString('en-US')+' 个公司年度');
      el(readout,'span','',finite(g.se)?'标准误 '+g.se.toFixed(4)+(rate?'%':''):'标准误不可用');
      return title(g)+'，均值 '+value(g.mean)+'，'+g.n+' 个公司年度，标准误 '+(finite(g.se)?g.se.toFixed(4)+(rate?'%':''):'不可用');
    },0);
    base();
    plot.onpointerleave=e=>{if(e.pointerType!=='touch'&&!plot.matches(':focus-visible'))base()};
    plot.onblur=base;
  }
  function annual(w,h,small) {
    const selectedHigh=grouped&&state.combined?grouped:high;
    const visible=state.middle?[...groups].reverse():[selectedHigh,low];
    const shade=g=>g===selectedHigh?teal:g===low?navy:
      ['#6c899a','#ad772d','#788875'][groups.indexOf(g)-1];
    const size=years.length;
    const nums=visible.flatMap(g=>g.series).filter(finite);
    const yrange=scale(nums,5);
    const labelWidth=Math.max(...yrange.ticks.map(t=>t[1].length),3);
    const left=Math.max(34,labelWidth*(small?6.2:7.5)+9);
    const right=w-(small?20:25),top=33,bottom=h-39;
    const dx=(right-left)/Math.max(1,size-1);
    const x=i=>size===1?(left+right)*.5:left+dx*i;
    const y=v=>bottom-yrange.map(v)*(bottom-top);
    for(const [num,label] of yrange.ticks) {
      line(left,y(num),right,y(num),num===0?'#a5bac4':'#e3ebee',1);
      text(left-8,y(num),label,'end','#5b7282',small?11:12);
    }
    const skip=Math.max(1,Math.ceil((small?47:51)/dx));
    years.forEach((yr,i)=>{
      if(i===size-1||(!(i%skip)&&(size-1-i)*dx>=40))text(x(i),h-15,yr,'middle','#587080',small?11:12);
    });
    if(!state.middle) {
      // Shade only years with data for both groups; never bridge a missing year.
      for(let i=1;i<size;i++) {
        const pts=[selectedHigh.series[i-1],selectedHigh.series[i],low.series[i],low.series[i-1]];
        if(pts.every(finite)) draw('polygon',{points:pts.map((v,j)=>x(j===0||j===3?i-1:i)+','+y(v)).join(' '),fill:'#eaf6f3'});
      }
    }
    const guide=line(0,top-10,0,bottom+3,'#8aa6ae',1,'3 3');
    const marks=[];
    for(const g of [...visible].sort((a,b)=>Number(a===low||a===selectedHigh)-Number(b===low||b===selectedHigh))){
      const focused=g===low||g===selectedHigh, c=shade(g);
      let d='';
      g.series.forEach((v,i)=>{
        if(finite(v))d+=(i>0&&finite(g.series[i-1])?'L':'M')+x(i)+' '+y(v)+' ';
      });
      draw('path',{d,stroke:c,fill:'none','stroke-width':focused?2.8:1.6,
          'stroke-linejoin':'round','stroke-linecap':'round','stroke-dasharray':focused?'none':'4 4'});
      g.series.forEach((v,i)=>{
        if(finite(v)) dot(x(i),y(v),focused?3.9:2.6,g===low?'#fff':c,g===low?navy:'#fff',g===low?2:1.1);
      });
      marks.push([g,dot(0,0,focused?5.8:4,c,'#fff',1.6)]);
    }
    const active=text(0,13,'','middle',teal,13,650);
    if(!nums.length) text(w/2,h/2,'所选组别暂无有效观测','middle',grey,14);
    interact(size,false,p=>size===1?0:(p-left)/dx,i=>{
      guide.setAttribute('x1',x(i));guide.setAttribute('x2',x(i));
      active.setAttribute('x',x(i));active.textContent=years[i];
      for(const [g,mark] of marks) {
        const v=g.series[i];
        mark.setAttribute('visibility',finite(v)?'visible':'hidden');
        if(finite(v)){mark.setAttribute('cx',x(i));mark.setAttribute('cy',y(v))}
      }
      readout.replaceChildren();
      const words=[(years[i]-1)+' 年分组 → '+years[i]+' 年表现'];
      el(readout,'b','',words[0]);
      for(const g of visible) {
        const name=rowName(g);
        const item=el(readout,'span','key',name+' ');
        item.style.setProperty('--dot',shade(g));
        el(item,'b','',value(g.series[i]));
        words.push(title(g)+' '+value(g.series[i]));
      }
      return words.join('，');
    },size-1);
    plot.onblur=null;
  }
  let width=0;
  function paint(){
    const w=Math.floor(plot.clientWidth);
    if (w<180) return;
    width=w;
    const h=bounded(Math.round(w*.35),222,260);
    // Recreate the plot only on data, viewport or view changes.
    svg.replaceChildren();
    svg.setAttribute('height',h);
    svg.setAttribute('viewBox','0 0 '+w+' '+h);
    readout.replaceChildren();
    if(state.trends) annual(w,h,w<455);
    else compare(w,h,w<455);
  }
  setup();
  const observer=new ResizeObserver(()=>{if(Math.floor(plot.clientWidth)!==width)paint()});
  observer.observe(plot);
  return ()=>observer.disconnect();
}
