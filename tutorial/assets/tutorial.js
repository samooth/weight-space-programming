// Tutorial WSP — shared interactions (offline)
(function(){
  "use strict";

  // --- background canvas ---
  const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const canvas = document.getElementById('bg-canvas');
  if (canvas && !prefersReduced){
    const ctx = canvas.getContext('2d');
    let w, h, pts;
    function resize(){
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
      const n = Math.min(90, Math.floor(w*h/18000));
      pts = Array.from({length:n}, () => ({
        x: Math.random()*w, y: Math.random()*h,
        vx: (Math.random()-0.5)*0.3, vy: (Math.random()-0.5)*0.3,
        r: Math.random()*1.6+0.4
      }));
    }
    function tick(){
      ctx.clearRect(0,0,w,h);
      for (const p of pts){
        p.x += p.vx; p.y += p.vy;
        if (p.x<0||p.x>w) p.vx*=-1;
        if (p.y<0||p.y>h) p.vy*=-1;
        ctx.beginPath(); ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
        ctx.fillStyle = 'rgba(124,92,255,0.55)'; ctx.fill();
      }
      for (let i=0;i<pts.length;i++){
        for (let j=i+1;j<pts.length;j++){
          const a=pts[i], b=pts[j];
          const d=Math.hypot(a.x-b.x,a.y-b.y);
          if (d<110){
            ctx.strokeStyle = 'rgba(34,211,238,'+(0.12*(1-d/110))+')';
            ctx.lineWidth=1;
            ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
          }
        }
      }
      if (running) requestAnimationFrame(tick);
    }
    let running = true;
    document.addEventListener('visibilitychange', ()=>{
      running = !document.hidden;
      if (running) tick();
    });
    // guard requestAnimationFrame scheduling
    const _raf = requestAnimationFrame;
    // patch tick by replacing its trailing scheduler via string replace on function source not possible;
    // instead wrap globally: redefine tick with guard by editing source below.
    resize();
    tick();
    window.addEventListener('resize', resize);
  }

  // --- scroll progress ---
  const progress = document.getElementById('progress');
  function updateProgress(){
    if (!progress) return;
    const sc = document.documentElement.scrollTop || document.body.scrollTop;
    const height = (document.documentElement.scrollHeight - document.documentElement.clientHeight) || 1;
    const pct = Math.round(sc/height*100);
    progress.style.width = pct+'%';
    progress.setAttribute('aria-valuenow', pct);
  }
  window.addEventListener('scroll', updateProgress, {passive:true});
  updateProgress();

  // --- reveal on scroll ---
  const io = new IntersectionObserver((entries)=>{
    entries.forEach(e=>{
      if (e.isIntersecting){ e.target.classList.add('visible'); io.unobserve(e.target); }
    });
  }, {threshold:0.12});
  document.querySelectorAll('.reveal').forEach(el=>io.observe(el));
  // Reveal elements already in view immediately so the first paint is never blank.
  function revealInView(){
    document.querySelectorAll('.reveal:not(.visible)').forEach((el)=>{
      const r = el.getBoundingClientRect();
      if (r.top < window.innerHeight * 0.95 && r.bottom > 0) el.classList.add('visible');
    });
  }
  revealInView();
  window.addEventListener('scroll', revealInView, {passive:true});

  // --- counters ---
  function animateCount(el){
    const target = parseInt(el.getAttribute('data-count'),10);
    if (isNaN(target)) return;
    // On small screens (or reduced motion) show the final value immediately.
    if (prefersReduced || (window.matchMedia && window.matchMedia('(max-width:640px)').matches)){
      el.textContent = target;
      return;
    }
    let cur = 0;
    const step = Math.max(1, Math.ceil(target/40));
    const t = setInterval(()=>{
      cur = Math.min(target, cur+step);
      el.textContent = cur;
      if (cur>=target) clearInterval(t);
    }, 40);
  }
  const cio = new IntersectionObserver((entries)=>{
    entries.forEach(e=>{
      if (e.isIntersecting){ animateCount(e.target); cio.unobserve(e.target); }
    });
  }, {threshold:0.4});
  document.querySelectorAll('[data-count]').forEach(el=>cio.observe(el));

  // --- copy buttons ---
  document.querySelectorAll('.copy-btn').forEach(btn=>{
    btn.addEventListener('click', ()=>{
      const block = btn.closest('.command-block');
      const pre = block && block.querySelector('pre');
      if (!pre) return;
      const text = pre.textContent;
      const done = ()=>{ const old=btn.textContent; btn.textContent='Copiado'; setTimeout(()=>btn.textContent=old||'Copiar',1200); };
      if (navigator.clipboard && navigator.clipboard.writeText){
        navigator.clipboard.writeText(text).then(done).catch(()=>fallback(text,done));
      } else fallback(text,done);
    });
  });
  function fallback(text,done){
    const ta=document.createElement('textarea'); ta.value=text; ta.style.position='fixed'; ta.style.opacity='0';
    document.body.appendChild(ta); ta.select();
    try{ document.execCommand('copy'); done(); }catch(e){}
    ta.remove();
  }

  // --- hints with penalties ---
  document.querySelectorAll('.hint-ladder').forEach(ladder=>{
    const stepCard = ladder.closest('[data-step]');
    const stepId = stepCard ? stepCard.getAttribute('data-step') : (location.pathname);
    const btns = ladder.querySelectorAll('button[data-hint]');
    btns.forEach(btn=>{
      const hintKey = stepId + ':hint' + btn.getAttribute('data-hint');
      const p0 = loadProgress();
      if (p0.hints && p0.hints[hintKey]){
        btn.disabled = true;
        btn.textContent = 'Pista usada';
      }
      btn.addEventListener('click', ()=>{
        const lvl = btn.getAttribute('data-hint');
        const hint = ladder.querySelector('.hint[data-level="'+lvl+'"]');
        if (hint) hint.classList.add('show');
        btn.disabled = true;
        btn.textContent = 'Pista usada';
        const p = loadProgress();
        if (!p.hints) p.hints = {};
        if (!p.hints[hintKey]){
          p.hints[hintKey] = true;
          saveProgress(p);
          updateScore();
          updateMetrics();
        }
      });
    });
  });

  function computeScore(){
    const p = loadProgress();
    const done = Object.keys(p).filter(k=>k!=='hints' && p[k]===true).length;
    const hints = Object.values(p.hints||{}).reduce((a,b)=>a+b,0);
    return Math.max(0, done*10 - hints*2);
  }
  function updateScore(){
    document.querySelectorAll('[data-score]').forEach(el=>{
      el.textContent = computeScore();
    });
  }
  updateScore();

  // --- step completion ---
  const STORAGE_KEY = 'wsp-tutorial-progress';
  const WSP_EXPECTED_FINGERPRINT = 'sha256:36408cc3b53198cb5e419eb59cdcfc3fea567ef7736fcac81a168ba8ec64efda';
  const SESSION_STEP_IDS = {
    s1: ['s1-step1','s1-step2','s1-step3','s1-quiz','s1-pred','s1-guide','s1-step5'],
    s2: ['s2-step1','s2-step2','s2-quiz1','s2-pred','s2-guide','s2-step3','s2-step4','s2-step5'],
    s3: ['s3-step1','s3-step2','s3-quiz','s3-step3','s3-step4','s3-step5','s3-step6','s3-pred','s3-guide'],
    s4: ['s4-step1','s4-step2','s4-step3','s4-quiz','s4-pred','s4-step5','s4-step6','s4-guide']
  };
  const SESSION_CHECKPOINT = { s1:'s1-guide', s2:'s2-guide', s3:'s3-guide' };
  function loadProgress(){
    try{ return JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}'); }catch(e){ return {}; }
  }
  function saveProgress(p){ try{ localStorage.setItem(STORAGE_KEY, JSON.stringify(p)); }catch(e){} }
  function updateStepUI(){
    const p = loadProgress();
    document.querySelectorAll('[data-step]').forEach(card=>{
      const id = card.getAttribute('data-step');
      if (p[id]){
        card.classList.add('done');
        const st = card.querySelector('.step-status');
        if (st) st.textContent = 'completado';
      }
    });
    // hub progress bars: progress lives in localStorage, not in the hub DOM
    document.querySelectorAll('[data-session-progress]').forEach(bar=>{
      const sid = bar.getAttribute('data-session-progress');
      const steps = SESSION_STEP_IDS[sid] || [];
      if (!steps.length) return;
      const done = steps.filter(id=>p[id]===true).length;
      const pct = Math.round(done/steps.length*100);
      bar.style.width = pct+'%';
      const label = document.querySelector('[data-session-label="'+sid+'"]');
      if (label) label.textContent = pct+'% completado ('+done+'/'+steps.length+')';
    });
  }
  document.querySelectorAll('.step-done-btn').forEach(btn=>{
    btn.addEventListener('click', ()=>{
      const card = btn.closest('[data-step]');
      if (!card) return;
      const id = card.getAttribute('data-step');
      const p = loadProgress();
      p[id] = true;
      saveProgress(p);
      updateStepUI();
      updateMetrics();
      updateScore();
      btn.textContent = 'Hecho ✓';
      btn.disabled = true;
    });
  });
  updateStepUI();
  window.wspRefresh = function(){ updateStepUI(); updateMetrics(); updateScore(); };

  function updateMetrics(){
    const p = loadProgress();
    const done = Object.keys(p).filter(k=>k!=='hints'&&k!=='times'&&p[k]===true).length;
    const hints = Object.values(p.hints||{}).reduce((a,b)=>a+b,0);
    document.querySelectorAll('[data-done-count]').forEach(el=>el.textContent=done);
    document.querySelectorAll('[data-hint-count]').forEach(el=>el.textContent=hints);
  }
  updateMetrics();

  // --- adaptive mode ---
  const modeBtn = document.getElementById('mode-toggle');
  function applyMode(deep){
    const y = window.scrollY;
    document.body.classList.toggle('deep-mode', deep);
    if (modeBtn) modeBtn.textContent = deep ? 'Modo rápido' : 'Modo profundo';
    try{ localStorage.setItem('wsp-tutorial-mode', deep?'deep':'fast'); }catch(e){}
    requestAnimationFrame(()=>window.scrollTo(0,y));
  }
  let deep = true;
  try{ deep = localStorage.getItem('wsp-tutorial-mode') !== 'fast'; }catch(e){}
  applyMode(deep);
  if (modeBtn){
    modeBtn.addEventListener('click', ()=>applyMode(!document.body.classList.contains('deep-mode')));
  }
  // --- responsive menu ---
  (function(){
    const toggle = document.getElementById('menu-toggle');
    const menu = document.getElementById('primary-menu');
    if (!toggle || !menu) return;
    function setOpen(open){
      menu.classList.toggle('open', open);
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      toggle.setAttribute('aria-label', open ? 'Cerrar menú' : 'Abrir menú');
    }
    toggle.addEventListener('click', (e)=>{ e.stopPropagation(); setOpen(!menu.classList.contains('open')); });
    menu.querySelectorAll('a').forEach(a=>a.addEventListener('click', ()=>setOpen(false)));
    document.addEventListener('click', (e)=>{
      if (!menu.contains(e.target) && !toggle.contains(e.target)) setOpen(false);
    });
    document.addEventListener('keydown', (e)=>{ if (e.key === 'Escape') setOpen(false); });
    window.addEventListener('resize', ()=>{ if (window.innerWidth > 640) setOpen(false); });
  })();
  // --- progressive unlocking ---
  (function(){
    const p = loadProgress();
    const s1done = p[SESSION_CHECKPOINT.s1]===true;
    const s2 = document.getElementById('session-s2');
    if (s2 && !s1done){ s2.classList.add('locked'); s2.setAttribute('aria-disabled','true'); s2.href = '#'; }

    const s2done = p[SESSION_CHECKPOINT.s2]===true;
    const s3 = document.getElementById('session-s3');
    if (s3 && !s2done){ s3.classList.add('locked'); s3.setAttribute('aria-disabled','true'); s3.href = '#'; }

    const s3done = p[SESSION_CHECKPOINT.s3]===true;
    const s4 = document.getElementById('session-s4');
    if (s4 && !s3done){ s4.classList.add('locked'); s4.setAttribute('aria-disabled','true'); s4.href = '#'; }
  })();
  window.exportSession = function(){
    const p = loadProgress();
    const notesEl = document.getElementById('session-notes');
    const payload = {
      exported_at: new Date().toISOString(),
      score: computeScore(),
      progress: p,
      notes: notesEl ? notesEl.value : ''
    };
    const blob = new Blob([JSON.stringify(payload,null,2)], {type:'application/json'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'wsp-session.json';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  document.querySelectorAll('[data-export]').forEach(b=>{
    b.addEventListener('click', window.exportSession);
  });

  // --- client-side validation ---
  // Pure extractors kept separate so the export formats can be tested directly.
  window.wspExtractFingerprint = function(data){
    return (data.meta && data.meta.fingerprint)
      || (data.model && data.model.fingerprint)
      || data.fingerprint;
  };
  window.wspExtractChanged = function(data){
    const cmp = data.compare || {};
    if (cmp.changed_params !== undefined) return cmp.changed_params;
    return cmp.summary ? cmp.summary.changed_params : null;
  };

  window.validateFingerprint = function(inputId, feedbackId, expected){
    const expectedValue = expected || WSP_EXPECTED_FINGERPRINT;
    const input = document.getElementById(inputId);
    const fb = document.getElementById(feedbackId);
    if (!input || !input.files || !input.files.length){ if(fb){fb.textContent='Selecciona un archivo.';fb.className='feedback bad';} return; }
    const reader = new FileReader();
    reader.onload = function(e){
      try{
        const data = JSON.parse(e.target.result);
        const fp = window.wspExtractFingerprint(data);
        if (fb){
          if (fp === expectedValue){ fb.textContent='Fingerprint válido.'; fb.className='feedback ok'; }
          else { fb.textContent='No coincide. Esperado: '+expectedValue; fb.className='feedback bad'; }
        }
      }catch(err){
        if (fb){ fb.textContent='JSON inválido.'; fb.className='feedback bad'; }
      }
    };
    reader.readAsText(input.files[0]);
  };

  window.validateChanged = function(inputId, expected, feedbackId){
    const input = document.getElementById(inputId);
    const fb = document.getElementById(feedbackId);
    if (!input || !input.files || !input.files.length){ if(fb){fb.textContent='Selecciona un archivo.';fb.className='feedback bad';} return; }
    const reader = new FileReader();
    reader.onload = function(e){
      try{
        const data = JSON.parse(e.target.result);
        const changed = window.wspExtractChanged(data);
        if (fb){
          if (changed === expected){ fb.textContent='Cambios validados: '+changed; fb.className='feedback ok'; }
          else { fb.textContent='Esperado '+expected+', encontrado '+changed; fb.className='feedback bad'; }
        }
      }catch(err){
        if (fb){ fb.textContent='JSON inválido.'; fb.className='feedback bad'; }
      }
    };
    reader.readAsText(input.files[0]);
  };

  // Prediction-before-reveal: validate a guess, then unlock a hidden panel.
  window.wspPrediction = function(inputId, expected, feedbackId, revealId){
    const inp = document.getElementById(inputId);
    const fb = document.getElementById(feedbackId);
    const reveal = revealId ? document.getElementById(revealId) : null;
    if (!inp || !fb) return;
    const val = inp.value.trim().toLowerCase();
    const ok = (Array.isArray(expected) ? expected : [expected])
      .map(x => String(x).toLowerCase()).includes(val);
    fb.textContent = ok ? 'Correcto. Ya puedes revelar el resultado.' : 'Todavía no. Piensa en el experimento y vuelve a intentar.';
    fb.className = 'feedback ' + (ok ? 'ok' : 'bad');
    if (ok && reveal) reveal.hidden = false;
    if (ok){
      const step = inp.closest('[data-step]');
      if (step){
        const p = loadProgress();
        p[step.getAttribute('data-step')] = true;
        saveProgress(p);
        updateStepUI();
        updateMetrics();
      }
    }
  };

  window.wspQuiz = function(inputId, expected, feedbackId){
    const inp = document.getElementById(inputId);
    const fb = document.getElementById(feedbackId);
    if (!inp || !fb) return;
    const val = inp.value.trim().toLowerCase();
    const ok = (Array.isArray(expected)? expected : [expected]).map(x=>String(x).toLowerCase()).includes(val);
    fb.textContent = ok ? 'Correcto.' : 'No es eso. Revisa el diff o el explorador.';
    fb.className = 'feedback ' + (ok?'ok':'bad');
    if (ok){
      // mark nearest step done
      const step = inp.closest('[data-step]');
      if (step){
        const p = loadProgress();
        p[step.getAttribute('data-step')] = true;
        saveProgress(p);
        updateStepUI();
      }
      // store quiz result
      try{ const pr = loadProgress(); if(!pr.quizResults) pr.quizResults={}; pr.quizResults[inputId]=true; saveProgress(pr); }catch(e){}
    } else {
      try{ const pr = loadProgress(); if(!pr.quizResults) pr.quizResults={}; pr.quizResults[inputId]=false; saveProgress(pr); }catch(e){}
    }
  };
})();
