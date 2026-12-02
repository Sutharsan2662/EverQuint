'use strict';
// Authentication UI uses server-issued HttpOnly cookies; no credentials in browser storage.
(() => {
  let account=null, enabled=false, mode='user', registering=false, notice=null, generation=0, pending=false;
  let adminTab='users', adminOffset=0, adminFilter=null, adminRequest=0, savedOffset=0, savedRequest=0;
  const pageSize=20;
  const show=(id,visible)=>{$(id).hidden=!visible;};
  const msg=(text,good=false)=>{const e=$('authMessage');e.textContent=text;e.classList.toggle('good',good);e.hidden=!text;};
  const date=value=>{if(!value)return '—';const d=new Date(value);return Number.isNaN(d.getTime())?'—':d.toLocaleString();};
  const display=value=>value==null?'—':String(value);
  async function api(path,body){
    const options={cache:'no-store',credentials:'same-origin'};
    if(body!==undefined)Object.assign(options,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const response=await fetch(path,options);
    let data;try{data=await response.json();}catch{}
    if(!response.ok){const err=new Error(typeof data?.detail==='string'?data.detail:`Request failed (${response.status}).`);err.status=response.status;throw err;}
    return data;
  }
  function passwordVisibility(visible){$('authPassword').type=visible?'text':'password';$('showPassword').textContent=visible?'Hide':'Show';$('showPassword').setAttribute('aria-pressed',String(visible));}
  function updateForm(){
    const admin=mode==='admin';
    if(admin)registering=false;
    $('userMode').classList.toggle('active',!admin);$('adminMode').classList.toggle('active',admin);
    $('userMode').setAttribute('aria-pressed',String(!admin));$('adminMode').setAttribute('aria-pressed',String(admin));
    $('authEyebrow').textContent=admin?'RESTRICTED ACCESS':registering?'NEW MEMBER':'MEMBER ACCESS';
    $('authTitle').textContent=admin?'Administrator access.':registering?'Create your account.':'Welcome back.';
    $('authSubtitle').textContent=admin?'Sign in with your configured administrator credentials.':registering?'Choose a username and a strong password.':'Sign in to your learning workspace.';
    $('authPassword').autocomplete=registering?'new-password':'current-password';$('authPassword').minLength=registering?12:1;
    $('authConfirm').required=registering;$('authConfirm').minLength=registering?12:0;$('acceptNotice').required=registering;
    show('confirmGroup',registering);show('registrationNotice',registering);show('registerLink',!admin);show('adminHint',admin);
    $('registerPrompt').textContent=registering?'Already registered?':'New to AptitudeIQ?';$('toggleRegister').textContent=registering?'Sign in':'Create an account';
    $('authSubmit').textContent=pending?'Please wait…':registering?'Create account →':admin?'Sign in as administrator →':'Sign in →';
    $('authSubmit').disabled=pending|| (registering&&!notice);
    for(const id of ['userMode','adminMode','toggleRegister','authUsername','authPassword','authConfirm','acceptNotice','showPassword'])$(id).disabled=pending;
  }
  function resetForm(keepUsername=false){if(!keepUsername)$('authUsername').value='';$('authPassword').value='';$('authConfirm').value='';$('acceptNotice').checked=false;passwordVisibility(false);}
  function clearWorkspace(){
    generation++;adminRequest++;savedRequest++;
    state.config=null;state.usage=null;state.history=[];state.current=null;state.rows=[];state.step=1;
    for(const id of ['result','historyList','benchResult','usageContent','examples','adminContent','savedHistoryList'])$(id).replaceChildren();
    $('question').value='';$('hint').value='';questionCount();$('benchStatus').textContent='';error('');show('result',false);show('pipeline',false);
    if($('usageDialog').open)$('usageDialog').close();
    adminTab='users';adminFilter=null;adminOffset=0;savedOffset=0;busy(false);
  }
  function hideWorkspace(){show('appShell',false);show('mainNav',false);show('accountBadge',false);show('providerButton',false);show('logoutButton',false);show('adminNav',false);show('savedHistory',false);}
  function loginScreen(message=''){
    account=null;clearWorkspace();hideWorkspace();show('authShell',true);show('authLoading',false);show('authUnavailable',false);show('authPanel',true);
    mode='user';registering=false;pending=false;resetForm();updateForm();msg(message);$('authUsername').focus();
  }
  function unavailable(message){account=null;clearWorkspace();hideWorkspace();show('authShell',true);show('authLoading',false);show('authPanel',false);show('authUnavailable',true);$('authUnavailableText').textContent=message;}
  async function enterWorkspace(user){
    account=user;clearWorkspace();const current=generation;
    hideWorkspace();show('authShell',true);show('authPanel',false);show('authUnavailable',false);show('authLoading',true);
    try {
      const ok=await init();
      if(current!==generation)return;
      if(ok!==true)throw new Error('Workspace scripts are out of sync. Apply the full frontend update and refresh.');
    }catch(e){
      if(current!==generation)return;
      if(e.status===401&&enabled){loginScreen('Please sign in again.');return;}
      console.error('Workspace initialization failed:',e);
      unavailable(e.message||'Cannot initialize the workspace.');return;
    }
    const admin=user?.role==='admin';
    $('accountBadge').textContent=user?`${user.username}${admin?' · Admin':''}`:'';
    show('accountBadge',!!user);show('logoutButton',!!user);show('adminNav',admin);show('savedHistory',!!user);
    document.querySelector('[data-page="evaluation"]').hidden=!state.config.benchmark_enabled||(enabled&&!admin);
    show('authShell',false);show('appShell',true);show('mainNav',true);show('providerButton',true);
    navigate(admin?'admin':'solver');
  }
  async function boot(){
    hideWorkspace();show('authShell',true);show('authPanel',false);show('authUnavailable',false);show('authLoading',true);
    try{
      try{notice=await api('/api/auth/notice');enabled=true;}
      catch(e){if(e.status!==404)throw e;enabled=false;notice=null;}
      if(!enabled){await enterWorkspace(null);return;}
      $('noticeText').textContent=`${notice.notice} Activity is retained for ${notice.retention_days} days.`;
      $('loginNotice').textContent=`${notice.notice} Retention: ${notice.retention_days} days.`;
      try{const user=await api('/api/auth/me');await enterWorkspace(user);}
      catch(e){if(e.status===401)loginScreen();else throw e;}
    }catch(e){unavailable(e.message);}
  }
  $('retryAuth').onclick=boot;
  $('userMode').onclick=()=>{mode='user';registering=false;resetForm();updateForm();msg('');};
  $('adminMode').onclick=()=>{mode='admin';registering=false;resetForm();updateForm();msg('');};
  $('toggleRegister').onclick=()=>{registering=!registering;resetForm(true);updateForm();msg('');};
  $('showPassword').onclick=()=>passwordVisibility($('authPassword').type==='password');
  $('authForm').onsubmit=async e=>{
    e.preventDefault();if(pending)return;
    const username=$('authUsername').value.trim(),password=$('authPassword').value;
    if(registering&&!/^[a-z0-9][a-z0-9_.-]{2,39}$/i.test(username)){msg('Use 3–40 letters, numbers, dots, underscores or hyphens.');return;}
    if(registering&&password!==$('authConfirm').value){msg('Passwords do not match.');return;}
    if(registering&&(!$('acceptNotice').checked||!notice)){msg('Please acknowledge the activity logging notice.');return;}
    pending=true;updateForm();msg('');
    try{
      if(registering){await api('/api/auth/register',{username,password,accept_activity_logging:true});registering=false;resetForm(true);msg('Account created. Sign in with your new credentials.',true);}
      else{
        const user=await api('/api/auth/login',{username,password});
        // Server role, not the selected tab, determines authorization.
        resetForm();await enterWorkspace(user);
      }
    }catch(e){msg(e.message);$('authPassword').value='';$('authConfirm').value='';}
    finally{pending=false;updateForm();}
  };
  $('logoutButton').onclick=async()=>{
    if(state.busy||pending)return;pending=true;$('logoutButton').disabled=true;
    try{await api('/api/auth/logout',{});loginScreen('Signed out successfully.');}
    catch(e){if(e.status===401)loginScreen();else{window.alert('Sign out failed. Please retry.');}}
    finally{pending=false;$('logoutButton').disabled=false;}
  };
  function expired(){if(enabled)loginScreen('Your session has expired. Please sign in again.');else unavailable('The server requires authentication. Retry to refresh the configuration.');}
  function activityCard(a,includeUser=false){
    const title=includeUser?`${a.username} · `:'';
    return `<article class="card activity-card"><div class="row wrap"><span class="tiny muted">${esc(title)}${esc(date(a.timestamp))}</span><span class="activity-status">${esc(a.status)}</span></div><h3>${esc(a.question)}</h3>${a.answer!=null?`<p class="activity-answer"><strong>Answer:</strong> ${esc(a.answer)}</p>`:''}<div class="activity-meta"><span>${esc(a.category||'Unclassified')}</span><span>Evidence: ${esc(display(a.score))}${a.score==null?'':'/100'}</span><span>${esc(display(a.api_calls))} API calls</span><span>${esc(display(a.tokens))} tokens</span><span>${a.latency==null?'—':esc(fmt(a.latency))+' s'}</span></div></article>`;
  }
  function empty(text){return `<div class="empty">${esc(text)}</div>`;}
  async function loadHistory(){
    if(!account)return;const ticket=++savedRequest,session=generation,offset=savedOffset;
    $('savedHistoryList').innerHTML=empty('Loading saved activity…');$('savedPrev').disabled=true;$('savedNext').disabled=true;
    try{
      const data=await api(`/api/history?limit=${pageSize+1}&offset=${offset}`);if(ticket!==savedRequest||session!==generation)return;
      if(!Array.isArray(data))throw new Error('Unexpected activity response.');
      const visible=data.slice(0,pageSize);$('savedHistoryList').innerHTML=visible.length?visible.map(a=>activityCard(a)).join(''):empty('No saved activity yet.');
      $('savedPage').textContent=`Page ${Math.floor(offset/pageSize)+1}`;$('savedPrev').disabled=offset===0;$('savedNext').disabled=data.length<=pageSize;
    }catch(e){if(ticket!==savedRequest||session!==generation)return;if(e.status===401){expired();return;}$('savedHistoryList').innerHTML=empty(e.message);$('savedPrev').disabled=offset===0;}
  }
  $('savedRefresh').onclick=()=>loadHistory();$('savedPrev').onclick=()=>{savedOffset=Math.max(0,savedOffset-pageSize);loadHistory();};$('savedNext').onclick=()=>{savedOffset+=pageSize;loadHistory();};
  async function loadAdmin(){
    if(account?.role!=='admin')return;const ticket=++adminRequest,session=generation,offset=adminOffset,tab=adminTab;
    document.querySelectorAll('[data-admin-tab]').forEach(b=>{const on=b.dataset.adminTab===tab;b.classList.toggle('active',on);b.setAttribute('aria-pressed',String(on));});
    show('adminFilterText',!!adminFilter);show('adminClearFilter',!!adminFilter);$('adminFilterText').textContent=adminFilter?`Showing records for ${adminFilter.username}`:'';
    $('adminContent').innerHTML=empty('Loading records…');$('adminPrev').disabled=true;$('adminNext').disabled=true;
    const query=new URLSearchParams({limit:String(pageSize+1),offset:String(offset)});if(adminFilter&&tab!=='users')query.set('user_id',String(adminFilter.id));
    try{
      const data=await api(`/api/admin/${tab}?${query}`);if(ticket!==adminRequest||session!==generation)return;
      if(!Array.isArray(data))throw new Error('Unexpected administration response.');
      const rows=data.slice(0,pageSize);
      if(!rows.length)$('adminContent').innerHTML=empty('No records found.');
      else if(tab==='users'){
        $('adminContent').innerHTML=`<div class="table-wrap"><table class="admin-table"><thead><tr><th>Username</th><th>Role / state</th><th>Created</th><th>Last login</th><th>Questions solved</th><th>API calls</th><th>Activity</th></tr></thead><tbody>${rows.map((u,i)=>`<tr><td><strong>${esc(u.username)}</strong></td><td>${esc(u.role)} · ${u.active?'Enabled':'Disabled'}</td><td>${esc(date(u.created_at))}</td><td>${esc(date(u.last_login))}</td><td>${esc(u.questions_solved)}</td><td>${esc(u.api_calls)}</td><td><button type="button" class="text-button" data-user-row="${i}">View</button></td></tr>`).join('')}</tbody></table></div>`;
        $('adminContent').querySelectorAll('[data-user-row]').forEach(b=>b.onclick=()=>{const u=rows[Number(b.dataset.userRow)];adminFilter={id:u.id,username:u.username};adminTab='activity';adminOffset=0;loadAdmin();});
      }else if(tab==='activity')$('adminContent').innerHTML=rows.map(a=>activityCard(a,true)).join('');
      else $('adminContent').innerHTML=`<div class="table-wrap"><table class="admin-table"><thead><tr><th>Username</th><th>Time</th><th>Result</th></tr></thead><tbody>${rows.map(a=>`<tr><td>${esc(a.username)}</td><td>${esc(date(a.timestamp))}</td><td>${a.success?'Successful':'Failed'}</td></tr>`).join('')}</tbody></table></div>`;
      $('adminPage').textContent=`Page ${Math.floor(offset/pageSize)+1}`;$('adminPrev').disabled=offset===0;$('adminNext').disabled=data.length<=pageSize;
    }catch(e){if(ticket!==adminRequest||session!==generation)return;if(e.status===401){expired();return;}$('adminContent').innerHTML=empty(e.message);$('adminPrev').disabled=offset===0;}
  }
  document.querySelectorAll('[data-admin-tab]').forEach(b=>b.onclick=()=>{adminTab=b.dataset.adminTab;adminOffset=0;if(adminTab==='users')adminFilter=null;loadAdmin();});
  $('adminClearFilter').onclick=()=>{adminFilter=null;adminOffset=0;loadAdmin();};$('adminRefresh').onclick=loadAdmin;$('adminPrev').onclick=()=>{adminOffset=Math.max(0,adminOffset-pageSize);loadAdmin();};$('adminNext').onclick=()=>{adminOffset+=pageSize;loadAdmin();};
  window.AptitudeAuth={expired,loadHistory,loadAdmin};
  boot();
})();
