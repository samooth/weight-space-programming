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
      btn.addEventListener('click', ()=>{
        const lvl = btn.getAttribute('data-hint');
        const hint = ladder.querySelector('.hint[data-level="'+lvl+'"]');
        if (hint) hint.classList.add('show');
        const p = loadProgress();
        if (!p.hints) p.hints = {};
        p.hints[stepId] = (p.hints[stepId]||0) + 1;
        saveProgress(p);
        updateScore();
        updateMetrics();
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
    // hub progress bars
    document.querySelectorAll('[data-session-progress]').forEach(bar=>{
      const sid = bar.getAttribute('data-session-progress');
      const steps = document.querySelectorAll('[data-step^="'+sid+'-"]');
      if (!steps.length) return;
      const done = Array.from(steps).filter(s=>loadProgress()[s.getAttribute('data-step')]).length;
      const pct = Math.round(done/steps.length*100);
      bar.style.width = pct+'%';
      const label = document.querySelector('[data-session-label="'+sid+'"]');
      if (label) label.textContent = pct+'% completado';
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
      btn.textContent = 'Hecho ✓';
      btn.disabled = true;
    });
  });
  updateStepUI();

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
  // --- progressive unlocking ---
  (function(){
    const p = loadProgress();
    const s1required = ['s1-step1','s1-step2','s1-step3'];
    const s1done = s1required.every(k=>p[k]===true);
    const s2 = document.getElementById('session-s2');
    if (s2 && !s1done){ s2.classList.add('locked'); s2.setAttribute('aria-disabled','true'); s2.href = '#'; }

    const s2required = ['s2-step1','s2-step2','s2-step3','s2-step4','s2-step5'];
    const s2done = s2required.every(k=>p[k]===true);
    const s3 = document.getElementById('session-s3');
    if (s3 && !s2done){ s3.classList.add('locked'); s3.setAttribute('aria-disabled','true'); s3.href = '#'; }

    const s3required = ['s3-step1','s3-step2','s3-step3'];
    const s3done = s3required.every(k=>p[k]===true);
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
  window.validateFingerprint = function(inputId, expected, feedbackId){
    const input = document.getElementById(inputId);
    const fb = document.getElementById(feedbackId);
    if (!input || !input.files || !input.files.length){ if(fb){fb.textContent='Selecciona un archivo.';fb.className='feedback bad';} return; }
    const reader = new FileReader();
    reader.onload = function(e){
      try{
        const data = JSON.parse(e.target.result);
        const fp = (data.meta && data.meta.fingerprint) || data.fingerprint;
        if (fb){
          if (fp === expected){ fb.textContent='Fingerprint válido.'; fb.className='feedback ok'; }
          else { fb.textContent='No coincide. Esperado: '+expected; fb.className='feedback bad'; }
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
        const changed = data.compare && data.compare.summary ? data.compare.summary.changed_params : null;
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
