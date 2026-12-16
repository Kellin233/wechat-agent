'use strict';
const $ = s => document.querySelector(s), page = $('#page'), dialog = $('dialog');
const token = location.hash.slice(1) || sessionStorage.getItem('login') || '';
history.replaceState(null,'','/');
sessionStorage.setItem('login', token);
document.body.classList.toggle('dark',localStorage.dark==='1');
const tabs=['运行概览','会话管理','人设与音色','模拟聊天','费用与预算','运行记录','系统设置','权限管理'];
const icons=['M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z','M4 17V5h16v12H9l-5 4zM8 9h8M8 13h5','M3 10v4M7 6v12M12 3v18M17 6v12M21 10v4','M9 3h6M12 3v4M4 7h16v13H4zM8 12v2M16 12v2M1 12v4M23 12v4','M4 3v18h17M9 15V9M14 15V4M19 15v-4','M4 3h16v18H4zM8 8h8M8 12h8M8 16h4','M3 6h8m4 0h6M3 12h3m4 0h11M3 18h10m4 0h4M11 4v4h4V4zM6 10v4h4v-4zM13 16v4h4v-4z'];
const states={stopped:'已停止',running:'运行中',starting:'正在连接',stopping:'正在停止',pausing:'正在暂停',paused:'已暂停'};
const names={klee:'可莉',keqing:'刻晴',assistant:'助手'}, labels={longhuhu_v3:'龙呼呼 · 童声',longanhuan:'龙安欢 · 元气女声',longanyang:'龙安洋 · 阳光男声'};
icons.push('M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8 11l3 3 5-6');
let tab=0,cfg,info,clones,dirty=false,selected,results={},timer,loading=false;
let people={},library={},drafts={},creating=false,logPages=[null],selectedDate,logPeer='';
const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'","&#39;");
const money=n=>'¥'+Number(n).toFixed(6).replace(/(\.\d\d)0+$/,'$1').replace(/(\.\d\d\d*?[1-9])0+$/,'$1');
const btn=(id,label,cl='')=>'<button type="button" data-act="'+id+'" class="'+cl+'">'+esc(label)+'</button>';
const card=(s,cl='')=>'<section class="card stack '+cl+'">'+s+'</section>';
const row=s=>'<div class="row">'+s+'</div>',between=(...parts)=>'<div class="between">'+parts.join('')+'</div>';
const chip=s=>'<span class="chip">'+esc(s)+'</span>';
const line=(label,v)=>'<div class="between line"><span>'+esc(label)+'</span><small>'+esc(v)+'</small></div>';
const check=(label,path,v)=>'<label class="check"><input type="checkbox" data-path="'+esc(path)+'" '+(v?'checked':'')+'>'+esc(label)+'</label>';
const field=(label,path,v,attr='')=>'<label>'+esc(label)+'<input data-path="'+esc(path)+'" value="'+esc(v)+'" '+attr+'></label>';
const select=(label,path,v,items)=>'<label>'+esc(label)+'<select data-path="'+esc(path)+'">'+Object.entries(items).map(([k,n])=>'<option value="'+esc(k)+'" '+(k===v?'selected':'')+'>'+esc(n)+'</option>').join('')+'</select></label>';
const personas=()=>Object.fromEntries(Object.keys(cfg.profiles).map(k=>[k,names[k]||k]));
const enabled=()=>cfg.peers.filter(p=>p.enabled);
const idle=()=>['stopped','paused'].includes(info.state);
function toast(s){clearTimeout(timer);$('#toast').textContent=s;$('#toast').hidden=false;timer=setTimeout(()=>$('#toast').hidden=true,4500)}
function ask(q,d){$('#question').textContent=q;$('#detail').textContent=d;dialog.returnValue='';dialog.showModal();return new Promise(resolve=>dialog.onclose=()=>resolve(dialog.returnValue==='ok'))}
async function api(action,args={}){
 const r=await fetch('/api/'+action,{method:'POST',headers:{'Authorization':'Bearer '+token,'Content-Type':'application/json'},body:JSON.stringify(args)});
 const data=await r.json();if(!r.ok)throw Error(data.error||'请求失败');return data;
}
async function load(){
 const d=await api('load');
 if(d.videoOnly){
  videoOnly=true;
  document.body.classList.add('video-only');
  document.title='微信 Agent · 视频设置';
  $('#crumb').textContent='微信 Agent · 服务端控制台';
  $('h1').textContent='视频设置';
  $('#status').replaceWith($('#exit'));
  $('aside').remove();
  page.innerHTML=videoBox;
  return videoSettings();
 }
 cfg=d.settings;info=d.summary;clones=d.clones;dirty=false;
 people=d.people||{};library=d.library||{};
 for(const [key,person] of Object.entries(people))names[key]=person.name;
 if(!cfg.profiles[selected])selected=cfg.profiles.klee?'klee':Object.keys(cfg.profiles)[0];
 render();
}
function header(){
 $('#status').innerHTML='<i></i>'+states[info.state];$('#status').className='badge '+(info.state==='running'?'on':'');
 const warning=info.activity?.desktop;
 if(warning?.includes('请检查')){$('#notice').textContent=warning;$('#notice').hidden=false;$('#save').hidden=!dirty;return}
 $('#save').hidden=!dirty;$('#notice').textContent=info.error||(!idle()&&tab===6?'视频设置可直接应用，修改其他配置需先暂停自动回复。':!idle()&&[1,2,4].includes(tab)?'配置修改需暂停自动回复后保存。':'');$('#notice').hidden=!$('#notice').textContent;
}
function render(){
 header();$('h1').textContent=tabs[tab];
 $('nav').innerHTML=tabs.map((s,i)=>'<button data-act="tab'+i+'" class="'+(i===tab?'active':'')+'"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"><path d="'+icons[i]+'"/></svg>'+s+'</button>').join('');
 page.innerHTML=[overview,peers,voices,simulate,costs,logs,settings,permissions][tab]();
 if(tab===0||tab===5)page.insertAdjacentHTML(tab===0?'beforeend':'afterbegin',activity());
 if(tab===6)videoSettings().catch(e=>toast(e.message));
 if(tab===7)refreshPermissions().catch(e=>toast(e.message));
 if(tab===4)report().catch(e=>toast(e.message));
 if(tab===5)refreshRecords().catch(e=>toast(e.message));
}
const scene='<svg viewBox="0 0 500 230" preserveAspectRatio="xMaxYMax slice" aria-hidden="true"><defs><linearGradient id="fade"><stop stop-color="#dff2e8"/><stop offset="1" stop-color="#dff2e8" stop-opacity="0"/></linearGradient></defs><circle cx="369" cy="83" r="48" fill="#fff3c4"/><path d="M0 182Q79 164 164 135T281 108T389 121T500 73V230H0Z" fill="#b4dfca"/><path d="M0 169Q92 208 175 162T321 148T500 95V230H0Z" fill="#7ac4a2"/><path d="M0 203Q200 131 303 183T500 150V230H0Z" fill="#389773"/><path d="M150 230Q258 172 347 193T500 167V230Z" fill="#1b6b56"/><path d="M225 62q8-4 14 4q4-9 14-10M269 35q6-2 10 4q4-8 11-8" fill="none" stroke="#407c66" stroke-width="2"/><path d="M0 0h185v230H0Z" fill="url(#fade)"/><g fill="#175947"><path d="M451 188l14-40h-7l11-33 12 33h-7l14 40zM408 200l10-30h-6l10-25 10 25h-6l13 30z"/></g></svg>';
function overview(){
 const n=enabled().length,active=info.state==='running';
 const hero='<section class="hero">'+scene+'<small>WECHAT AGENT</small><h2>'+(active?'正在监听 '+n+' 个会话':idle()?'自动回复'+states[info.state]:states[info.state])+'</h2><p>'+(!n?'选择允许回复的好友或群聊，开启你的第一次对话。':esc(cfg.account)+' · '+n+' 个会话已启用')+'</p>'+row(idle()?btn(n?'start':'tab1',n?(info.state==='paused'?'恢复回复':'启动回复'):'配置会话','primary')+btn('tab3','模拟聊天'):(active?btn('pause','暂停回复','primary'):'')+btn('stop','停止服务'))+'</section>';
 const stat=(s,n,d)=>'<section class="card"><p>'+s+'</p><div class="stat">'+n+'</div><small>'+d+'</small></section>';
 return hero+'<div class="cards">'+stat('今日已回复',(info.sent.text||0)+(info.sent.voice||0)+'<em>条</em>','文字 '+(info.sent.text||0)+'　语音 '+(info.sent.voice||0))+stat('今日费用',money(info.daily[info.day]||0),'每日预算 ¥'+esc(cfg.daily))+stat('本月费用',money(info.month),'本月调用 '+info.calls+' 次')+'</div><div class="grid">'+card(between('<h2>近七日费用</h2>'+btn('tab4','用量明细 ↗'))+chart()+'<small>北京时间 · 按 API 标价折算，含预留</small>')+card(between('<h2>连接状态</h2>'+btn('devices','检测设备'))+'<div>'+line('微信账号',active?cfg.account:'监听未连接')+line(cfg.model==='environment'?'原版模型':cfg.model,info.llm?'密钥已配置':'待配置')+line('阿里云百炼',info.tts?'密钥已配置':'待配置')+line('虚拟麦克风',info.cable)+'</div>')+'</div>';
}
function chart(){
 const days=Array.from({length:7},(_,i)=>new Date(Date.parse(info.day)-(6-i)*86400000).toISOString().slice(0,10));
 const values=days.map(d=>info.daily[d]||0),peak=Math.max(...values),total=values.reduce((a,b)=>a+b,0);
 if(!days.includes(selectedDate))selectedDate=info.day;
 const axis=peak?Number((peak*1.15).toPrecision(2)):1;
 const bars=days.map((d,i)=>{
  const y=values[i]?Math.max(2,values[i]*100/axis):0;
  return '<button data-act="day'+d+'" class="column" aria-pressed="'+(d===selectedDate)+'" title="'+d+' · '+money(values[i])+'"><span style="height:'+y+'%"></span><small>'+d.slice(5).replace('-','/')+'</small></button>'
 }).join('');
 return '<div id="trend">'+between('<strong>合计 '+money(total)+'</strong>',chip('日均 '+money(total/7)))+
 '<div class="plot"><div class="ticks">'+[1,.5,0].map(n=>'<small>'+money(axis*n)+'</small>').join('')+'</div><div class="bars">'+bars+'</div></div>'+
 between('<small>'+selectedDate+(info.counts?'　'+(info.counts[selectedDate]||0)+' 次调用':'')+'</small>','<strong>'+money(info.daily[selectedDate]||0)+'</strong>')+'</div>'
}
function peers(){
 return card(between('<h2>添加白名单</h2>'+chip(enabled().length+' 个已启用'))+'<p>搜索会读取当前登录微信的联系人和群名。新会话默认关闭，请逐个确认。</p>'+row('<input id="query" placeholder="好友备注、昵称或群名" style="flex:1">'+btn('search','搜索微信','primary'))+'<div id="results"></div>')+
 (cfg.peers.length?cfg.peers.map((p,i)=>{
 const path='peers.'+i+'.',group=p.id.endsWith('@chatroom');
 return card(between('<div><h2>'+esc(p.name)+'</h2><small>'+esc(p.id)+'</small></div>'+row(chip(group?'群聊':'好友')+check('启用',path+'enabled',p.enabled)+btn('remove'+i,'移除','danger')))+select('会话人设',path+'persona',p.persona,personas())+row(check('允许语音回复',path+'voice',p.voice)+(group?check('接收所有新文字（关闭时仅 @）',path+'all',p.all):'')+check(group?'允许引用转写群语音':'转写收到的语音',path+'asr',p.asr))+(group?'<div class="fields">'+['daily','monthly'].map((k,j)=>field(j?'群月预算（元）':'群日预算（元）',path+k,p[k],'type="number" min="0" step="0.01" placeholder="使用全局设置"')).join('')+'</div>':''))
 }).join(''):card('<div class="empty">还没有添加会话。当前不会读取或回复任何聊天。</div>'));
}
function picker(){return select('人设','selected',selected,personas())}
function voiceLabel(voice){
 if(!voice)return '文字';
 if(voice===clones[selected])return library[voice]||((names[selected]||selected)+' · 复刻音色');
 return labels[voice]||voice
}
function voices(){
 if(!people[selected])return card('<h2>当前后台仍在使用旧版</h2><p>更新人设和音色管理需要重新启动控制台。请在方便时停止回复、退出控制台，再打开管理页面。</p>'+picker()+line('当前音色',voiceLabel(clones[selected]||cfg.profiles[selected].voice_id))+row(['日常','开心','委屈','惊讶'].map((n,i)=>btn('preview'+i,n+' ▷')).join(''))+'<div id="player"></div>');
 const p=cfg.profiles[selected],path='profiles.'+selected+'.';
 const bound=!!clones[selected],locked=['klee','keqing'].includes(selected);
 const source=bound||locked?line('当前音色',voiceLabel(clones[selected]||p.voice_id)):
  select('默认音色',path+'voice_id',p.voice_id,{[p.voice_id]:p.voice_id,...labels})+
  (p.voice_id==='longhuhu_v3'?select('声音角色',path+'voice_role',p.voice_role,{'':'默认','可爱孩童':'可爱孩童','元气少女':'元气少女','傲娇公主':'傲娇公主','机器人':'机器人'}):'');
 const key=creating?'new':selected;
 const editor=card(between('<h2>'+(creating?'新增人设':'人设提示词')+'</h2>',chip(creating?'新角色':names[selected]))+
 (creating?'<label>人设名称<input id="newName" maxlength="32" value="'+esc(drafts.name||'')+'" placeholder="例如 旅行者"></label>':'')+
 '<label>系统提示词（Prompt）<textarea id="prompt" maxlength="30000" placeholder="描述身份、性格、表达方式和对话示例">'+esc(drafts[key]??(creating?'':people[selected].prompt))+'</textarea></label>'+
 between('<small>保存后用于模拟聊天和后续回复</small>',row(btn('discardPrompt',creating?'取消创建':'还原编辑')+btn('savePrompt',creating?'创建人设':'保存提示词','primary'))));
 return card(between(picker(),row(btn('newPersona','新增人设')+btn('newVoice','添加音色','primary'))),'studio-head')+
 (creating?editor:'<div class="grid studio">'+editor+card('<h2>声音设置</h2>'+
 source+
 field('语速倍数',path+'voice_rate',p.voice_rate,'type="number" min="0.5" max="2" step="0.01"')+
 '<p>'+(bound?'音色随人设切换。下方按钮切换示例台词，语速只影响播放节奏。':'')+'每次试听通过百炼合成，计入费用。</p>'+row(['日常','开心','委屈','惊讶'].map((n,i)=>btn('preview'+i,n+' ▷')).join(''))+'<div id="player"></div>')+
 '</div>')+
 card(between('<h2>音色库</h2>',chip(Object.keys(library).length+' 个音色'))+
 '<details id="voiceManage"'+(bound?'':' open')+'><summary>管理音色绑定 · '+esc(names[selected])+'</summary><div class="stack">'+
 (Object.keys(library).length?select('从音色库选择','library','',{'':'选择已保存音色',...library}):'')+
 '<div class="fields"><label>音色名称<input id="voiceName" maxlength="60" placeholder="为音色取个名字"></label><label>复刻音色 ID<input id="voiceid" placeholder="粘贴已有 ID 或上传样本生成"></label></div>'+
 row(btn('register','保存到音色库')+btn('bind','检查并绑定','primary')+(bound?btn('reset','恢复默认音色'):''))
 +(['klee','keqing'].includes(selected)?'<h3>'+esc(names[selected])+' · D 版录音样本</h3>'+row('<a download href="/samples/'+selected+'-D.wav">下载 WAV</a>'+btn('cloneD','复刻并绑定 D 版','primary'))+'<small>请确认有权使用样本。将使用本机配置的百炼账号创建独立音色。</small>':'')
 +'<h3>从录音复刻</h3><input id="file" type="file" accept=".wav"><label class="check"><input id="authorized" type="checkbox">我有权使用此声音并同意上传至百炼</label>'+btn('enroll','创建复刻音色')+'<small>上传不超过 10 MB 的 WAV。创建后加入音色库，检查并绑定后才改变当前人设。</small></div></details>');
}
function simulate(){return card(between('<h2>独立单轮模拟</h2>'+picker())+'<p>全部工具可用。联网、模型和语音调用可能产生费用。权限、记忆和提醒仅在本轮临时库生效，消息不会发到微信。</p><div class="fields"><label>场景<select id="simScope"><option value="dm">私聊</option><option value="group">群聊</option></select></label><label class="check"><input type="checkbox" id="simAdmin">模拟超级管理员</label></div><textarea id="message" maxlength="1000" placeholder="试试：用语音告诉我，今天最开心的事是什么？"></textarea>'+row(btn('simulate','生成回复','primary')+btn('clear','清空'))+'<div id="player" class="stack"></div>')}


function costs(){
 return '<div id="spending" class="stack">'+spending()+'</div>'+
 card(between('<h2>预算额度</h2>',chip('用量达到 80% 提醒'))+'<div class="fields">'+['daily','monthly'].map((k,i)=>field(i?'每月上限（元）':'每日上限（元）',k,cfg[k],'type="number" min="0" step="0.01"')).join('')+'</div><p>填 0 暂停调用。额度按北京时间重置，群聊可在会话管理里设置更低限额。</p>')+
 card(between('<h2>用量明细</h2>'+row(select('时间','period','本月',{本月:'本月',今天:'今天'})+select('分组','by','',{'':'模型',会话:'会话',人设:'人设',日期:'日期',消息:'消息'})))+'<pre id="report"></pre><small>根据返回用量和公开单价折算，未扣除免费额度。实际扣款以供应商账单为准。</small>');
}
function spending(){
 const budget=(label,used,cap)=>{
  const pct=cap>0?used*100/cap:0;
  return card(between('<h3>'+label+'</h3>',chip(cap>0?pct.toFixed(1)+'% 已用':'调用已暂停'))+
   '<div class="stat">'+money(used)+' <small>/ '+money(cap)+'</small></div><progress class="'+(pct>=80?'warn':'')+'" value="'+Math.min(100,pct)+'" max="100"></progress>'+
   '<small>'+(cap>=used?'剩余 '+money(cap-used):'超出 '+money(used-cap))+'</small>')
 };
 const kinds={chat:'模型对话',tts:'语音合成',asr:'语音转写'};
 const rows=Object.entries(info.breakdown||{}).sort((a,b)=>b[1]-a[1]).map(([kind,v])=>{
  const share=info.month?v*100/info.month:0;
  return '<div class="share">'+between('<strong>'+esc(kinds[kind]||kind)+'</strong>',money(v)+' · '+share.toFixed(1)+'%')+'<progress max="100" value="'+share+'"></progress></div>'
 }).join('');
 return '<div class="fields">'+budget('今日费用',info.daily[info.day]||0,+cfg.daily)+budget('本月费用',info.month,+cfg.monthly)+'</div>'+
 '<div class="grid">'+card('<h2>近七日费用</h2>'+chart())+card('<h2>本月费用构成</h2>'+(rows||(info.breakdown?'<p>本月暂无调用</p>':'<p>重启控制台后可查看费用构成</p>'))+'<small>共 '+info.calls+' 次调用，含预留金额</small>')+'</div>'
}
async function report(){const el=$('#report');el.textContent=(await api('report',{query:$('[data-path=period]').value+' '+$('[data-path=by]').value})).text}
function logs(){
 const filters=btn('historyAll','全部会话',!logPeer?'primary':'')+
  cfg.peers.map((p,i)=>btn('history'+i,p.name,p.id===logPeer?'primary':'')).join('');
 return card(between('<h2>收发消息</h2>',row(filters)))+'<div id="records">'+records()+'</div>'
}
function records(){
 const entries=info.recent.map(r=>{
  const received=r.direction==='in',peer=cfg.peers.find(p=>p.id===r.conversation_id);
  const status=({received:'收到',sent:'已发送',failed:'发送失败',pending:'待发',inflight:'发送中'})[r.status]||r.status;
  const label=status+' · '+(r.kind==='voice'?(received?'语音转写':'语音朗读稿'):'文字');
  if(!('text' in r))return line(new Date(r.created_at*1000).toLocaleString(),label+' '+(r.reason||''));
  const who=received?(r.sender_name||r.sender_id||'未知发送人'):
   ['我（Agent）',names[r.sender_name]||r.sender_name,names[r.persona]||r.persona].filter(Boolean).join(' · ');
  const detail=[r.sender_id!==who?r.sender_id:'',peer?.name||r.conversation_id].filter(Boolean).join('　·　');
  return '<article class="record '+(received?'incoming':'outgoing')+'">'+
   between('<strong>'+esc(who)+'</strong>',row('<small>'+new Date(r.created_at*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai'})+'</small>'+chip(label)))+
   '<small>'+esc(detail)+'</small>'+(r.reason?'<small>'+esc(r.reason)+'</small>':'')+
   '<div class="reply'+(received?' user':'')+'">'+esc(r.text||'无可显示正文')+'</div></article>'
 }).join('');
 return card(between('<small>按记录时间倒序 · 北京时间</small>',row((logPages.length>1?btn('prevLog','上一页'):'')+chip('第 '+logPages.length+' 页')+(info.more?btn('nextLog','下一页'):'')))+'<div class="stack" id="messages">'+(entries||'<p>暂无收发记录</p>')+'</div>')
}
async function refreshRecords(){
 const cursor=logPages.at(-1),peer=logPeer,next=await api('state',{records:true,before:cursor,conversation:peer});
 if(tab!==5||cursor!==logPages.at(-1)||peer!==logPeer)return;
 info=next;header();$('#records').innerHTML=records()
}
function activity(){
 const a=info.activity||{},events=(a.events||[]).slice(-6).reverse();
 const summary=row(chip(a.desktop||states[info.state])+chip('排队 '+(a.queued||0))+chip('重连 '+(a.recoveries||0)+' 次')+
  chip('近期平均回复 '+(a.average==null?'—':a.average.toFixed(2)+' 秒')));
 return '<div id="activity">'+(info.state==='running'?card('<h2>消息处理进度</h2>'+summary+
  (events.map(e=>line(new Date(e.start*1000).toLocaleTimeString(),e.steps.map(([label,t])=>
   esc(label)+(t>e.start?' +'+(t-e.start).toFixed(2)+'s':'')).join(' → '))).join('')||'<small>等待新消息</small>')):'')+'</div>'
}
let grants=[],adminMatches=[];
const optionsHtml=items=>Object.entries(items).map(([k,n])=>'<option value="'+esc(k)+'">'+esc(n)+'</option>').join('');
function permissions(){
 const groups=cfg.peers.filter(p=>p.id.endsWith('@chatroom'));
 return card('<h2>超级管理员</h2><div id="adminState"></div><div id="adminEdit" hidden><div class="row"><input id="adminSearch" placeholder="微信好友昵称或备注">'+btn('findAdmin','搜索联系人')+'</div><div id="adminMatches"></div></div><small>保存后下次启动生效。接收管理员私聊指令需要在会话管理中启用该好友。</small>')+
 card('<h2>群成员权限</h2><small>群权限只在所选群生效。请暂停自动回复后再修改。</small>'+
 (groups.length?'<label>管理群聊<select id="permGroup">'+optionsHtml(Object.fromEntries(groups.map(p=>[p.id,p.name])))+'</select></label>'+row(btn('refreshRoster','读取微信成员')+btn('refreshGrants','刷新权限'))+'<div id="grantList" class="stack"></div>':'<p>请先在会话管理中添加群聊。</p>'))
}
async function refreshPermissions(refresh=false){
 const group=$('#permGroup')?.value||'',root=$('#adminState'),d=await api('permissions',{group,refresh});
 if(tab!==7||root!==$('#adminState')||group!==($('#permGroup')?.value||''))return;
 root.innerHTML=between('<strong>'+esc(d.admin||'未设置')+'</strong>',d.external?chip('系统环境变量管理'):d.admin?btn('clearAdmin','清除管理员','danger'):'');
 $('#adminEdit').hidden=d.external||!idle();
 if(!group)return;
 grants=d.grants;
 const members=Object.fromEntries(Object.entries(d.members).map(([k,n])=>[k,n+' · '+k]));
 $('#grantList').innerHTML=(idle()&&Object.keys(members).length?'<div class="fields"><label>群成员<select id="permUser">'+optionsHtml(members)+'</select></label><label>权限<select id="permCap">'+optionsHtml(d.caps)+'</select></label></div>'+row(btn('grantMember','授予权限','primary')):'')+
 (grants.map((g,i)=>between('<span>'+esc(members[g.user_id]||g.user_id)+' · '+esc(d.caps[g.capability]||g.capability)+'</span>',idle()?btn('revokeGrant'+i,'收回','danger'):'')).join('')||'<p>暂无授权</p>')
}
let videoOnly=false;
const videoBox='<div id="videoSettings" class="card stack">正在读取视频设置…</div>';
async function videoSettings(action='read'){
 const box=$('#videoSettings');
 if(!box||box.getAttribute('aria-busy')==='true')return;
 const args={};
 if(action==='save'){
  const limits={};
  for(const input of box.querySelectorAll('input')){
   if(!input.reportValidity())return;
   const key=input.dataset.video;
   limits[key]=(limits[key]||0)+input.valueAsNumber*Number(input.dataset.factor);
  }
  if(limits.bilibili_video_max_duration_s>1800||limits.video_max_duration_s>3600)
   throw Error('B 站最长可设 30 分钟，X 和小红书最长可设 60 分钟');
  args.limits=limits;
 }
 if(action==='reset'){
  if(!await ask('恢复视频默认值？','所有群的新链接将重新使用服务启动时的环境配置。'))return;
  args.reset=true;
 }
 box.setAttribute('aria-busy','true');
 try{
  const {limits,overridden}=await api('video',args);
  const input=(key,name,value,min,max,factor=1)=>'<label>'+name+'<input required type="number" data-video="'+key+'" data-factor="'+factor+'" min="'+min+'" max="'+max+'" step="1" value="'+esc(value)+'"></label>';
  const duration=(key,name,max)=>'<div class="stack compact"><h3>'+name+' <small>最多 '+max+' 分钟</small></h3><div class="fields">'+
   input(key,name+' · 分',Math.floor(limits[key]/60),0,max,60)+input(key,name+' · 秒',limits[key]%60,0,59)+'</div></div>';
  box.innerHTML=between('<h2>链接卡片视频</h2>',chip(overridden?'控制台设置':'环境默认值'))+
   '<p>对所有群的新链接生效，无需暂停自动回复。已生成的卡片不会重发。</p>'+
   '<div class="fields">'+duration('bilibili_video_max_duration_s','B 站',30)+duration('video_max_duration_s','X 和小红书',60)+'</div>'+
   '<small>填 0 分 0 秒可取消该平台的时长限制。超过时长或大小上限时，卡片保留原链接和可用预览。</small>'+
   '<div class="cards">'+input('max_video_mb','下载上限（MB）',limits.max_video_mb,0,200)+
   input('video_target_mb','压缩目标（MB）',limits.video_target_mb,0,100)+
   input('video_send_max_mb','发送上限（MB）',limits.video_send_max_mb,1,200)+'</div>'+
   '<small>下载上限 0–200 MB，填 0 关闭视频下载。压缩目标 0–100 MB，填 0 跳过压缩。发送上限 1–200 MB，始终限制单个成品。</small>'+
   row(btn('applyVideo','应用视频设置','primary')+btn('readVideo','重新读取')+btn('resetVideo','恢复视频默认值'));
  if(action!=='read')toast('视频设置已生效');
 }catch(e){
  if(!box.querySelector('input'))box.innerHTML='<p>无法读取视频设置</p>'+row(btn('readVideo','重试'));
  throw e;
 }finally{box.removeAttribute('aria-busy')}
}
function settings(){
 return videoBox+card('<h2>模型服务</h2>'+select('对话模型','model',cfg.model,{'deepseek-flash':'DeepSeek Flash','deepseek-v4-pro':'DeepSeek V4 Pro',environment:'沿用原版 .env（含规划模型）'})+
 check('启用语音收发（同时受环境配置和会话开关限制）','voiceEnabled',cfg.voiceEnabled!==false)+'<div>'+line('语音识别','Qwen3 ASR Flash')+line('语音合成','CosyVoice V3 Flash')+'</div><small>密钥由本机 .env 提供，不会发送到浏览器。点击重新加载可读取本地配置。</small>'+
 '<div class="fields">'+field('私聊主动语音概率（%）','dm',cfg.dm,'type="number" min="0" max="100"')+field('群聊主动语音概率（%）','group',cfg.group,'type="number" min="0" max="100"')+'</div>')+
 card('<h2>启动与外观</h2>'+check('登录 Windows 后启动本机控制台','autostart',cfg.autostart)+check('登录后同时启动白名单自动回复','autoReply',cfg.autoReply)+check('深色模式','dark',document.body.classList.contains('dark'))+row(btn('reload','重新加载')+btn('export','导出设置')+btn('import','导入设置')+'<input type="file" accept=".json" hidden id="importfile">')+'<small>导出仅包含人设音色、模型、语音概率和全局预算，不含好友、群聊、密钥和聊天内容。</small>');
}
function change(e){
 const el=e.target, key=el.dataset.path;if(!key)return;
 if(key==='selected'){selected=el.value;creating=false;render();return}
 if(key==='library'){$('#voiceid').value=el.value;$('#voiceName').value=library[el.value]||'';return}
 if(key==='dark'){document.body.classList.toggle('dark',el.checked);localStorage.dark=el.checked?'1':'0';return}
 if(key==='period'||key==='by'){report().catch(e=>toast(e.message));return}
 const path=key.split('.'),last=path.pop();let obj=cfg;for(const k of path)obj=obj[k];
 obj[last]=el.type==='checkbox'?el.checked:(['dm','group','voice_rate'].includes(last)?Number(el.value):el.value);
 dirty=true;header();if(last==='voice_id'||last==='autostart'){if(!cfg.autostart)cfg.autoReply=false;render()}
}
function showAudio(d,el){
 el.replaceChildren();
 for(const item of d.items?.length?d.items:[{kind:d.wav?'voice':'text',text:d.text}]){
  el.insertAdjacentHTML('beforeend','<div class="reply">'+esc(item.text)+'</div>');
  if(item.kind==='voice'&&d.wav){const a=document.createElement('audio');a.controls=true;a.src='data:audio/wav;base64,'+d.wav;el.append(a)}
 }
 el.insertAdjacentHTML('beforeend','<small>'+esc(voiceLabel(d.voice))+(d.dropped?' · 指令未生效':'')+(d.cost!=null?' · 费用 '+money(d.cost):'')+'</small>');
}
async function act(id){
 if(id==='applyVideo')return videoSettings('save');
 if(id==='readVideo')return videoSettings();
 if(id==='resetVideo')return videoSettings('reset');
 if(videoOnly&&id==='exit'){await api('exit');$('#exit').hidden=true;page.textContent='已退出控制台，自动回复不受影响。';return}
 if(id==='refreshRoster'||id==='refreshGrants')return refreshPermissions(id==='refreshRoster');
 if(id==='findAdmin'){
  if(dirty)throw Error('请先保存设置');
  const d=await api('search',{query:$('#adminSearch').value});
  if(tab!==7)return;
  adminMatches=Object.entries(d.items).filter(([k])=>!k.endsWith('@chatroom'));
  $('#adminMatches').innerHTML=adminMatches.map(([k,n],i)=>between('<span>'+esc(n)+' · '+esc(k)+'</span>',btn('setAdmin'+i,'设为管理员'))).join('')||'<p>没有匹配的好友</p>';return
 }
 if(id.startsWith('setAdmin')||id==='clearAdmin'){
  const uid=id==='clearAdmin'?'':adminMatches[Number(id.slice(8))][0];
  if(await ask('确认修改超级管理员？',uid?'新管理员 '+uid+' 将拥有全部管理权限。':'清除管理员将停用管理员指令。')){
   await api('admin',{id:uid});render();toast('管理员设置已保存')
  }return
 }
 if(id==='grantMember'||id.startsWith('revokeGrant')){
  if(dirty)throw Error('请先保存设置');
  const group=$('#permGroup').value,grant=id==='grantMember',g=grant?{user_id:$('#permUser').value,capability:$('#permCap').value}:grants[Number(id.slice(11))];
  if(await ask(grant?'确认授予群权限？':'确认收回群权限？',group+' · '+g.user_id+' · '+g.capability)){
   await api('grant',{group,user:g.user_id,cap:g.capability,grant});await refreshPermissions(true)
  }return
 }
 if(id.startsWith('tab')){tab=Number(id.slice(3));logPeer='';logPages=[null];info.recent=[];info.more=false;render();return}
 if(id==='nextLog'||id==='prevLog'){
  if(id==='nextLog'){const last=info.recent.at(-1);logPages.push([last.created_at,last.seq])}else logPages.pop();
  await refreshRecords();$('#records').scrollIntoView();return
 }
 if(id.startsWith('day')){selectedDate=id.slice(3);const trend=$('#trend');if(trend)trend.outerHTML=chart();return}
 if(id==='newPersona'){creating=true;render();$('#newName').focus();return}
 if(id==='newVoice'){if(creating){creating=false;render()}$('#voiceManage').open=true;$('#voiceName').focus();return}
 if(id==='discardPrompt'){delete drafts[creating?'new':selected];delete drafts.name;creating=false;render();return}
 if(id==='savePrompt'){
  if(dirty)throw Error('请先保存顶部设置');
  const args={prompt:$('#prompt').value,persona:creating?'':selected,original:people[selected].prompt,name:$('#newName')?.value};
  const saved=await api('persona',args);
  delete drafts[creating?'new':selected];creating=false;delete drafts.name;
  selected=saved.persona;await load();toast('人设已保存');return
 }
 if(id==='save'){
  if(!idle())throw Error('请先暂停自动回复');
  if(cfg.autoReply&&!await ask('确认启用登录后自动回复？','登录后将自动读取并回复所选会话，使用所选模型与百炼服务。'))return;
  await api('save',{settings:cfg});await load();toast('设置已保存');return
 }
 if(id==='exit'){if(await ask('退出本机控制台？','将同时停止自动回复。')){await api('exit');location.reload()}return}
 if(['pause','stop','start','devices'].includes(id)){
  if(id==='start'){
   if(dirty)throw Error('请先保存设置');
   if(!await ask('确认启动自动回复？','账号 '+cfg.account+'\n'+enabled().map(p=>p.name+' · '+(names[p.persona]||p.persona)).join('\n')+'\n新消息及相关上下文将由所选模型处理。已开启的语音转写和合成使用百炼，回复会实际发送至对应会话。'))return
  }
  info=await api(id);render();return
 }
 if(id==='reload'){if(dirty&&!await ask('放弃未保存的修改？','将重新加载本地设置。'))return;await api('reload');await load();return}
 if(id==='search'){
  const data=await api('search',{query:$('#query').value});results=Object.entries(data.items);
  $('#results').innerHTML='<small>登录账号 '+esc(data.account)+'</small>'+ (results.map(([key,name],i)=>'<div class="between line"><div>'+esc(name)+'<br><small>'+esc(key)+'</small></div>'+btn('add'+i,'添加')+'</div>').join('')||'<p>没有匹配的好友或群聊</p>');return
 }
 if(id.startsWith('add')){
  const [key,name]=results[Number(id.slice(3))];if(cfg.peers.some(p=>p.id===key))throw Error('会话已添加');
  cfg.peers.push({id:key,name,persona:selected,enabled:false,all:false,voice:false,asr:false,daily:'',monthly:''});dirty=true;render();return
 }
 if(id.startsWith('remove')){cfg.peers.splice(Number(id.slice(6)),1);dirty=true;render();return}
 if(id.startsWith('history')){
  logPeer=id==='historyAll'?'':cfg.peers[Number(id.slice(7))].id;
  logPages=[null];info.recent=[];info.more=false;render();return
 }
 if(id==='clear'){render();return}
 if(id==='export'){
  const {model,profiles,daily,monthly,dm,group}=cfg,a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify({model,profiles,daily,monthly,dm,group},null,2)],{type:'application/json'}));a.download='agent-settings.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);return
 }
 if(id==='import'){$('#importfile').click();return}
 if(dirty)throw Error('请先保存设置');
 if(id.startsWith('preview')||id==='simulate'){
  const el=$('#player');el.textContent='正在生成…';
  try{const d=id==='simulate'?await api('simulate',{persona:selected,text:$('#message').value,admin:$('#simAdmin').checked,group:$('#simScope').value==='group'}):await api('preview',{persona:selected,emotion:['neutral','happy','sad','surprised'][Number(id.slice(7))]});showAudio(d,el)}catch(e){el.textContent=e.message}return
 }
 if(id==='reset'||id==='bind'||id==='register'){
  const persona=selected,voice=$('#voiceid').value.trim(),name=$('#voiceName').value.trim();
  if(id!=='reset'&&!voice)throw Error('请选择音色或填写音色 ID');
  if(id==='register'&&!name)throw Error('请先填写音色名称');
  if(id==='bind'&&clones[persona]&&!await ask('更换复刻音色？',names[persona]+' 将改用 '+(library[voice]||voice)))return;
  await api(id,{persona,id:voice,name});
  if(id==='register'){library[voice]=name;render();toast('音色已保存');return}
  if(id==='reset')delete clones[persona];else clones[persona]=voice;
  if(tab===2&&selected===persona)render();
  toast('音色已更新');return
 }
 if(id==='cloneD'){
  const persona=selected,name=names[persona]+' D 版';
  if(!idle()||dirty)throw Error('请先暂停服务并保存设置');
  if(!await ask('确认有权使用并上传样本？',name+' 录音将上传至百炼，可能产生费用。就绪后会替换当前绑定。'))return;
  const response=await fetch('/samples/'+persona+'-D.wav');
  if(!response.ok)throw Error('未找到 D 版 WAV 文件');
  const blob=await response.blob(),reader=new FileReader();
  const sample=await new Promise((ok,bad)=>{reader.onload=()=>ok(reader.result.split(',')[1]);reader.onerror=bad;reader.readAsDataURL(blob)});
  const {id:voice}=await api('enroll',{persona,name,sample,authorized:true});
  library[voice]=name;
  toast('音色已加入音色库，正在等待百炼就绪');
  for(let i=0;i<20;i++){
   if(i)await new Promise(resolve=>setTimeout(resolve,3000));
   if(tab!==2||selected!==persona||!idle())break;
   try{await api('bind',{persona,id:voice})}
   catch(e){if(e.message.includes('尚未就绪'))continue;throw e}
   clones[persona]=voice;if(tab===2&&selected===persona)render();
   toast(name+' 已绑定');return
  }
  toast('已保存在音色库，稍后可检查并绑定，无需重复上传');return
 }
 if(id==='enroll'){
  const name=$('#voiceName').value.trim();if(!name)throw Error('请先填写音色名称');
  const file=$('#file').files[0],field=$('#voiceid');if(!file||file.size>10000000||!$('#authorized').checked)throw Error('请确认授权并选择 10 MB 以内的 WAV 文件');
  if(!await ask('上传样本并创建音色？','将向阿里云百炼上传所选音频。创建可能产生额外费用。'))return;
  const reader=new FileReader();const sample=await new Promise((ok,bad)=>{reader.onload=()=>ok(reader.result.split(',')[1]);reader.onerror=bad;reader.readAsDataURL(file)});
  field.value=(await api('enroll',{persona:selected,sample,authorized:true,name})).id;library[field.value]=name;toast('已加入音色库，部署完成后点击检查并绑定')
 }
}
document.addEventListener('input',e=>{
 if(e.target.id==='prompt')drafts[creating?'new':selected]=e.target.value;
 if(e.target.id==='newName')drafts.name=e.target.value
});
document.addEventListener('change',async e=>{
 if(e.target.id==='permGroup')return refreshPermissions().catch(e=>toast(e.message));
 if(e.target.id==='importfile'){
  try{const d=JSON.parse(await e.target.files[0].text());
   for(const k of ['model','daily','monthly','dm','group'])if(k in d)cfg[k]=d[k];
   for(const k of Object.keys(cfg.profiles))if(d.profiles?.[k])cfg.profiles[k]=d.profiles[k];
   dirty=true;render();toast('已导入，请检查并保存')
  }catch{toast('无效的配置文件')}
 }else change(e)
});
document.addEventListener('click',async e=>{
 const b=e.target.closest('button');if(!b||(!b.dataset.act&&!b.id))return;
 b.disabled=true;try{await act(b.dataset.act||b.id)}catch(err){toast(err.message)}finally{b.disabled=false}
});
async function poll(){
 if(!cfg||loading||document.hidden)return;
 loading=true;
 try{
  const prev=info,view=tab,cursor=logPages.at(-1),peer=logPeer,next=await api('state',{records:view===5,before:cursor,conversation:peer});
  if(prev!==info||view!==tab||cursor!==logPages.at(-1)||peer!==logPeer)return;
  info=next;
  if(!dirty&&next.peers&&JSON.stringify(next.peers)!==JSON.stringify(cfg.peers)){
   cfg.peers=next.peers;if([0,1,5,7].includes(tab)){render();return}
  }
  if(tab===7&&prev.state!==info.state){render();return}
  if(tab===7&&info.state==='running'){await refreshPermissions();if(tab!==view)return}
  if(tab===0&&(prev.state!==info.state||prev.month!==info.month||JSON.stringify(prev.sent)!==JSON.stringify(info.sent)))render();
  else{
   header();
   if(tab===5&&JSON.stringify(prev.recent)!==JSON.stringify(info.recent))$('#records').innerHTML=records();
   if(tab===4&&(prev.month!==info.month||prev.day!==info.day)){$('#spending').innerHTML=spending();await report();return}
   if(tab===0||tab===5){
    const container=$('#activity');
    if(container)container.outerHTML=activity();else render()
   }
  }
 }
 catch(e){$('#status').textContent='未连接';$('#notice').hidden=false;$('#notice').textContent=e.message}finally{loading=false}
}
load().catch(e=>{if(videoOnly)toast(e.message);else{page.textContent=e.message;$('#status').textContent='未连接'}});
setInterval(poll,5000);
setInterval(()=>{if(info?.state==='running'&&(tab===0||tab===5))poll()},750);
setInterval(()=>{if(['starting','pausing','stopping'].includes(info?.state))poll()},350);
document.addEventListener('visibilitychange',poll);
