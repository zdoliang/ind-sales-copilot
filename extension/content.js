// ============================================================
// 抖音自动回复助手 - Content Script v30
// 新增: 消息类型识别(图片/语音等→转人工) / 转人工通知(横幅+系统通知+标题闪烁)
//       连发消息防抖合并 / 人工接管检测 / 多标签页单实例锁 / 失败不丢消息 / 心跳上报
//       指纹加会话维度(防不同买家相同文本串台)
// ============================================================
console.log('[自动回复] content.js 已加载 ✅ v30');

const SERVER_URL = 'http://localhost:8000';
const VERSION = '30';
const DEBOUNCE_MS = 2500;      // 连发消息防抖等待
const MAX_MERGE = 3;           // 最多合并条数
const MAX_FAILURES = 2;        // 同一消息重试上限，超过则放弃避免死循环

const TAB_ID = (() => {
  let id = sessionStorage.getItem('dy_tab_id');
  if (!id) {
    id = 't' + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
    sessionStorage.setItem('dy_tab_id', id);
  }
  return id;
})();

let isAutoReplyEnabled = false;
let isProcessing = false;
let processedMessages = new Set();
let failureCounts = new Map();
let initOk = false;
let mutationObserver = null;
let lastReplyTime = 0;
let lastReplyKey = '';   // "会话|内容"，防止不同买家相同文本互相抑制
let isRouteChanging = false;
let isMarkingMessages = false;
let holdLock = false;

// ============================================================
// 单实例锁：多标签页同开时只让一个 tab 干活
// ============================================================
function tryAcquireLock() {
  try {
    const raw = localStorage.getItem('dy_active_tab');
    const now = Date.now();
    if (raw) {
      const lock = JSON.parse(raw);
      if (lock && lock.id !== TAB_ID && now - (lock.ts || 0) < 15000) {
        if (holdLock) console.log('[自动回复] 🔒 让出锁，另一标签页接管');
        holdLock = false;
        return false;
      }
    }
    localStorage.setItem('dy_active_tab', JSON.stringify({ id: TAB_ID, ts: now }));
    holdLock = true;
    return true;
  } catch (_) {
    return true;
  }
}

window.addEventListener('beforeunload', () => {
  try {
    const lock = JSON.parse(localStorage.getItem('dy_active_tab') || '{}');
    if (lock.id === TAB_ID) localStorage.removeItem('dy_active_tab');
  } catch (_) {}
});

// ============================================================
// 已处理指纹存储
// ============================================================
function loadProcessedMessages() {
  try {
    const savedVersion = localStorage.getItem('dy_version');

    if (savedVersion !== VERSION) {
      console.log(`[自动回复] 版本更新: ${savedVersion || 'none'} → ${VERSION}，清除旧数据`);
      localStorage.removeItem('dy_processed_messages');
      localStorage.setItem('dy_version', VERSION);
      return;
    }

    const saved = localStorage.getItem('dy_processed_messages');
    if (saved) {
      const arr = JSON.parse(saved);
      arr.forEach(id => processedMessages.add(id));
      console.log(`[自动回复] 从本地存储加载了 ${processedMessages.size} 条已处理消息`);
    }
  } catch (_) {
    localStorage.removeItem('dy_processed_messages');
    localStorage.setItem('dy_version', VERSION);
    console.log('[自动回复] 本地存储数据损坏，已清除');
  }
}

function saveProcessedMessages() {
  try {
    const arr = Array.from(processedMessages);
    localStorage.setItem('dy_processed_messages', JSON.stringify(arr));
  } catch (_) {}
}

function addProcessed(msgId) {
  processedMessages.add(msgId);
  // 防止长期运行集合无上限增长（超限后丢弃最早一半）
  if (processedMessages.size > 4000) {
    const arr = Array.from(processedMessages);
    processedMessages = new Set(arr.slice(-2000));
    console.log('[自动回复] 已处理记录超过上限，已裁剪至 2000 条');
  }
  saveProcessedMessages();
}
function isProcessed(msgId) {
  return processedMessages.has(msgId);
}

// 会话维度缓存：切买家后指纹命名空间随之改变；带 TTL 以适配 SPA 路由
let _scopeCache = { key: '', ts: 0, url: '' };
function getScopeKey() {
  const now = Date.now();
  const url = window.location.href;
  if (_scopeCache.key && url === _scopeCache.url && now - _scopeCache.ts < 10000) {
    return _scopeCache.key;
  }
  let key = '';
  try { key = String(getUserId() || 'default'); } catch (_) { key = 'default'; }
  _scopeCache = { key, ts: now, url };
  return key;
}

function generateMsgId(el, text) {
  const fp = text.replace(/\s+/g, '').slice(0, 50);
  const scope = getScopeKey();   // 会话维度，防止不同买家相同文本互相顶掉

  if (el && typeof el.getAttribute === 'function') {
    const dataE2e = el.getAttribute('data-e2e');
    if (dataE2e) return `e2e_${scope}_${dataE2e}_${fp}`;

    const dataMsgId = el.getAttribute('data-msg-id');
    if (dataMsgId) return `msgid_${scope}_${dataMsgId}_${fp}`;

    const dataId = el.getAttribute('data-id');
    if (dataId) return `id_${scope}_${dataId}_${fp}`;

    const elId = el.getAttribute('id');
    if (elId) return `elid_${scope}_${elId}_${fp}`;

    if (el.parentElement && typeof el.parentElement.getAttribute === 'function') {
      const parentE2e = el.parentElement.getAttribute('data-e2e');
      if (parentE2e) return `pe2e_${scope}_${parentE2e}_${fp}`;

      const parentMsgId = el.parentElement.getAttribute('data-msg-id');
      if (parentMsgId) return `pmsgid_${scope}_${parentMsgId}_${fp}`;
    }
  }

  let textHash = 0;
  for (let i = 0; i < fp.length; i++) {
    textHash = ((textHash << 5) - textHash) + fp.charCodeAt(i);
    textHash |= 0;
  }

  return `hash_${scope}_${textHash.toString(36)}_${fp}`;
}

function isFromOther(el) {
  if (!el || typeof el.parentElement !== 'object') return false;
  let p = el.parentElement;

  // 按 class 词元判断，避免 message/frame/home 等子串造成误判
  const selfRe = /^(self|mine|my|sender|outgoing|right)$/i;
  const selfHint = (cls) => {
    if (/isfrom(?:me|self)|from-?self|isself|issender/i.test(cls)) return true;
    return cls.split(/\s+/).some(t => selfRe.test(t) || /(?:^|[-_])(self|mine|outgoing)(?:$|[-_])/i.test(t));
  };
  const otherHint = (cls) => /isfrom(?:other|peer)|from-?other|isother|stack|opposite|incoming/i.test(cls);

  for (let i = 0; i < 8 && p; i++) {
    const pc = String(p.className || '');
    if (selfHint(pc)) return false;
    if (otherHint(pc)) return true;
    p = p.parentElement;
  }

  const style = window.getComputedStyle(el);
  if (style.float === 'right' || style.textAlign === 'right') return false;
  if (style.float === 'left' || style.textAlign === 'left') return true;

  const parentStyle = window.getComputedStyle(el.parentElement);
  if (parentStyle.float === 'right' || parentStyle.justifyContent === 'flex-end') return false;
  if (parentStyle.float === 'left' || parentStyle.justifyContent === 'flex-start') return true;

  for (let i = 0; i < 8 && p; i++) {
    const pc = String(p.className || '');
    if (/(?:^|\s|-)(right|end)(?:\s|-|$)/i.test(pc)) return false;
    if (/(?:^|\s|-)(left|start)(?:\s|-|$)/i.test(pc)) return true;
    p = p.parentElement;
  }

  return false;
}

// ============================================================
// 用户标识：优先从 URL 提取真实 uid，防昵称重名串会话
// ============================================================
function getUidFromUrl() {
  try {
    const u = new URL(window.location.href);
    for (const k of ['sec_user_id', 'conversation_id', 'conv_id', 'target_user_id']) {
      const v = u.searchParams.get(k);
      if (v) return v;
    }
    const m = u.pathname.match(/\/user\/([A-Za-z0-9\-_.]+)/);
    if (m) return m[1];
  } catch (_) {}
  return null;
}

function getUserId() {
  const uid = getUidFromUrl();
  if (uid) return 'uid_' + uid.slice(0, 24);
  const sels = [
    'div[class*="im-header"] span', 'div[class*="chat-header"] span',
    'header span', '[class*="im"] [class*="name"]', '[class*="chat"] [class*="name"]',
    '[data-e2e*="contact-name"]', '.user-name', '.contact-name',
    '[class*="nickname"]', '[class*="username"]'
  ];
  for (const s of sels) {
    try {
      const el = document.querySelector(s);
      if (el) {
        const n = el.textContent?.trim();
        if (n && n.length < 30) return `user_${n}`;
      }
    } catch (_) {}
  }
  return 'default';
}

// ============================================================
// 消息元素查找 + 类型识别
// ============================================================
const MEDIA_TYPE_MAP = {
  '图片': 'image', '视频': 'video', '语音': 'voice', '表情': 'emoji',
  '动图': 'emoji', '卡片': 'card', '商品': 'product', '链接': 'card', '位置': 'location',
};
const MEDIA_TEXT_RE = /^\[?(图片|视频|语音|表情|动图|卡片|商品|链接|位置)\]?$/;

function findMessageBubble(el) {
  let p = el.parentElement;
  for (let i = 0; i < 4 && p; i++, p = p.parentElement) {
    const cls = String(p.className || '');
    if (/message|msg|bubble|item/i.test(cls)) return p;
  }
  return el;
}

// 返回 'text' | 'image' | 'voice' | 'video' | 'emoji' | 'card' | ... | null(忽略)
function isPlausibleText(t) {
  return t.length >= 2 || /^[\p{Script=Han}\p{L}\p{N}？?！!。，,～~]+$/u.test(t);
}

function detectMsgType(el) {
  const text = (el.textContent || '').trim();

  const m = text.match(MEDIA_TEXT_RE);
  if (m) return MEDIA_TYPE_MAP[m[1]] || 'other';

  const scope = findMessageBubble(el);

  // 气泡含可见文本 → 当文本处理（图文混合时文本通常是问题本身）
  if (text && isPlausibleText(text)) {
    try {
      if (scope.querySelector('video')) return 'video';
      if (scope.querySelector('audio')) return 'voice';
    } catch (_) {}
    return 'text';
  }

  // 空文本：看媒体元素
  try {
    if (scope.querySelector('video')) return 'video';
    if (scope.querySelector('audio, [class*="voice"], [class*="Voice"]')) return 'voice';
    const imgs = scope.querySelectorAll('img');
    for (const img of imgs) {
      if (img.closest('[class*="avatar"], [class*="Avatar"]')) continue;
      const cls = String(img.className || '');
      if (/emoji|sticker/i.test(cls)) return 'emoji';
      const r = img.getBoundingClientRect();
      if (r.width >= 40 && r.height >= 40) return 'image';
      if (/image|picture/i.test(cls)) return 'image';
    }
    if (/\b(card|product|goods)\b/i.test(String(scope.className))) return 'card';
  } catch (_) {}

  return null; // 无文本无媒体 → 非消息节点
}

function findMessageElements() {
  const selectors = [
    'div[class*="MessageItemTextbubbleTextContent"]',
    'div[class*="text-content"]',
    'div[class*="message-content"]',
    'div[class*="bubble-text"]',
    'div[class*="chat-bubble"]',
    '[data-e2e*="message-text"]',
    '.message-text',
    '.chat-content',
    'span[class*="text"]',
    'div[class*="msg-content"]',
    'div[class*="msg-text"]',
    'div[class*="im-text"]',
    '[data-e2e*="chat-text"]',
    '.im-message-content',
    '.bubble-content',
    'div[data-msg-id]',
    'div[data-e2e*="bubble"]'
  ];

  // 空文本但含媒体的节点也进入候选（图片/语音消息）
  const accept = el => {
    const text = el.textContent?.trim() || '';
    if (text && isPlausibleText(text)) return true;
    try {
      const scope = findMessageBubble(el);
      return !!scope.querySelector('img, video, audio');
    } catch (_) { return false; }
  };

  // 并集扫描 + 按气泡去重：文本气泡选择器先命中时，图片/语音消息不会被短路漏掉
  const seenBubbles = new Set();
  const out = [];
  for (const sel of selectors) {
    let elements;
    try { elements = document.querySelectorAll(sel); } catch (_) { continue; }
    for (const el of elements) {
      if (!accept(el)) continue;
      let anchor;
      try { anchor = findMessageBubble(el); } catch (_) { anchor = el; }
      if (seenBubbles.has(anchor)) continue;
      seenBubbles.add(anchor);
      out.push(el);
    }
  }

  if (out.length > 0) {
    // 按文档顺序排序，保证 collectNewMessages 的 index 前后关系有意义
    try {
      out.sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) ? -1 : 1);
    } catch (_) {}
    return out;
  }

  try {
    const allDivs = document.querySelectorAll('div');
    const messageDivs = Array.from(allDivs).filter(el => {
      const text = el.textContent?.trim();
      const cls = String(el.className || '');
      return text && text.length >= 2 && text.length < 200 &&
             (cls.includes('text') || cls.includes('bubble') || cls.includes('message'));
    });
    if (messageDivs.length > 0) return messageDivs;
  } catch (_) {}

  return [];
}

function markExistingMessages() {
  if (isMarkingMessages) return;
  isMarkingMessages = true;

  try {
    const existing = findMessageElements();
    let c = 0;
    for (const el of existing) {
      const type = detectMsgType(el) || 'text';
      const text = (el.textContent || '').trim().slice(0, 50) || `[${type}]`;
      const msgId = generateMsgId(el, type + ':' + text);
      if (!isProcessed(msgId)) {
        addProcessed(msgId);
        c++;
      }
    }
    if (c > 0) console.log(`[自动回复] 标记 ${c}/${existing.length} 条历史消息为已处理`);
  } catch (e) {
    console.log('[自动回复] 标记历史消息失败:', e.message);
  } finally {
    isMarkingMessages = false;
  }
}

// ============================================================
// 转人工通知：页面横幅 + 浏览器系统通知 + 标题闪烁
// ============================================================
let bannerTimer = null;
let notifyPermAsked = false;
let titleTimer = null;
let rawTitle = '';
let handoffCount = 0;
let handoffNotified = new Set();   // 本轮挂起期间已提醒过的会话，防刷屏

function startTitleAlert() {
  try {
    if (!titleTimer) rawTitle = document.title || '';
    clearInterval(titleTimer);
    let flip = false;
    titleTimer = setInterval(() => {
      flip = !flip;
      document.title = flip ? `⚠️ ${handoffCount}条待人工` : rawTitle;
    }, 1500);
  } catch (_) {}
}

function stopTitleAlert() {
  if (titleTimer) {
    clearInterval(titleTimer);
    titleTimer = null;
    try { document.title = rawTitle; } catch (_) {}
  }
}

function showHandoffBanner(text) {
  try {
    let b = document.getElementById('dy-handoff-banner');
    if (!b) {
      b = document.createElement('div');
      b.id = 'dy-handoff-banner';
      b.style.cssText = `position:fixed;top:16px;left:50%;transform:translateX(-50%);z-index:1000000;` +
        `max-width:420px;padding:12px 16px;border-radius:10px;background:#fff7ed;` +
        `border:1px solid #fb923c;color:#9a3412;font-size:13px;line-height:1.5;` +
        `font-family:-apple-system,sans-serif;box-shadow:0 4px 16px rgba(0,0,0,0.12);` +
        `display:flex;align-items:flex-start;gap:10px;`;
      document.body.appendChild(b);
    }
    const esc = document.createElement('span');
    esc.textContent = '⚠️ ' + text;
    b.innerHTML = '';
    b.appendChild(esc);
    const btn = document.createElement('button');
    btn.textContent = '已处理';
    btn.style.cssText = 'flex-shrink:0;margin-left:8px;padding:4px 10px;border:1px solid #fb923c;' +
      'border-radius:6px;background:#fff;color:#9a3412;font-size:12px;cursor:pointer;';
    btn.onclick = () => {
      b.style.display = 'none';
      handoffCount = Math.max(0, handoffCount - 1);
      if (handoffCount === 0) stopTitleAlert();
      resolveHumanPending();
    };
    b.appendChild(btn);
    b.style.display = 'flex';
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(() => { b.style.display = 'none'; }, 120000);
  } catch (_) {}
}

function browserNotify(text) {
  try {
    if (typeof Notification === 'undefined') return;
    if (Notification.permission === 'granted') {
      new Notification('抖音自动回复 · 需人工处理', { body: text, tag: 'dy-handoff' });
    } else if (Notification.permission === 'default' && isAutoReplyEnabled && !notifyPermAsked) {
      notifyPermAsked = true;
      Notification.requestPermission();
    }
  } catch (_) {}
}

function notifyHuman(message, dedupeKey) {
  if (dedupeKey && handoffNotified.has(dedupeKey)) {
    showHandoffBanner(message);   // 只刷新横幅内容，不重复计数/闪烁
    return;
  }
  if (dedupeKey) handoffNotified.add(dedupeKey);
  handoffCount++;
  showHandoffBanner(message);
  browserNotify(message);
  startTitleAlert();
  updateUI('🙋 待人工回复');
  setTimeout(() => updateUI(), 20000);
}

async function resolveHumanPending() {
  handoffNotified.delete(getUserId());
  handoffCount = 0;
  stopTitleAlert();
  try {
    const uid = encodeURIComponent(getUserId());
    await fetch(`${SERVER_URL}/pending/resolve?user_id=${uid}`, { method: 'POST' });
  } catch (_) {}
}

// ============================================================
// 服务端请求
// ============================================================
async function askServer(message, msgType) {
  for (let a = 0; a < 2; a++) {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 60000);
      const res = await fetch(`${SERVER_URL}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message, user_id: getUserId(), msg_type: msgType,
          tab_id: TAB_ID,
        }),
        signal: ctrl.signal,
      });
      clearTimeout(t);
      if (res.status >= 500 || res.status === 0) {
        if (a === 0) { await new Promise(r => setTimeout(r, 2000)); continue; }
        return { ok: false, retryable: true };
      }
      if (!res.ok) return { ok: false, retryable: false };  // 4xx: 重试无意义
      const data = await res.json();
      return { ok: true, data };
    } catch (e) {
      if (a === 0) { await new Promise(r => setTimeout(r, 2000)); continue; }
      console.error('[自动回复] 服务端不可达:', e.message);
      return { ok: false, retryable: true };
    }
  }
  return { ok: false, retryable: true };
}

async function sendHeartbeat(scanned, error) {
  try {
    const p = new URLSearchParams({
      tab_id: TAB_ID, scanned: String(scanned),
      enabled: String(isAutoReplyEnabled), url: window.location.href,
      error: error || '',
    });
    await fetch(`${SERVER_URL}/heartbeat?${p}`, { method: 'POST' });
  } catch (_) {}
}

// ============================================================
// 新消息收集 + 主流程
// ============================================================
function collectNewMessages() {
  const array = Array.from(findMessageElements());
  const news = [];
  const scopeKey = getScopeKey();
  let lastSelfIndex = -1;
  let latestOtherIndex = -1;

  for (let i = array.length - 1; i >= 0; i--) {
    const el = array[i];
    if (!el || typeof el.textContent !== 'string') continue;

    const type = detectMsgType(el);
    if (!type) continue;

    const raw = (el.textContent || '').trim();
    const text = raw.slice(0, 100);
    const fpText = text || `[${type}]`;
    const msgId = generateMsgId(el, type + ':' + fpText);
    const isOther = isFromOther(el);

    if (!isOther) {
      if (!isProcessed(msgId)) addProcessed(msgId);
      if (lastSelfIndex < 0) lastSelfIndex = i;
      continue;
    }

    if (latestOtherIndex < 0) latestOtherIndex = i;
    if (isProcessed(msgId)) continue;
    if ((failureCounts.get(msgId) || 0) >= MAX_FAILURES) {
      console.log(`[自动回复] 放弃重试: "${fpText.slice(0, 30)}"`);
      addProcessed(msgId);
      notifyHuman(`自动回复连续失败，"${fpText.slice(0, 20)}" 未回复，请人工处理`, scopeKey);
      continue;
    }
    if (type === 'text' && text && `${scopeKey}|${text}` === lastReplyKey) {
      addProcessed(msgId);
      continue;
    }
    news.push({ el, text, type, msgId, index: i });
    if (news.length >= 6) break;
  }

  news.reverse(); // 按会话时间正序

  // 人工接管检测：卖家的回复出现在对方最新消息之后 → 不再抢答
  const humanTookOver = latestOtherIndex >= 0 && lastSelfIndex >= 0 && lastSelfIndex > latestOtherIndex;

  return { array, news, humanTookOver };
}

let lastCheckTime = 0;

async function checkAndReply() {
  if (!isAutoReplyEnabled || !initOk || isProcessing || isRouteChanging || isMarkingMessages) {
    return;
  }
  if (!tryAcquireLock()) return;

  const now = Date.now();
  if (now - lastReplyTime < 5000 || now - lastCheckTime < 2000) return;
  lastCheckTime = now;
  isProcessing = true;

  let scanError = '';

  try {
    let { array, news, humanTookOver } = collectNewMessages();

    if (news.length === 0) {
      // 卖家已亲自回复 → 尝试解除该会话的转人工挂起状态
      if (humanTookOver) resolveHumanPending();
      await sendHeartbeat(array.length, '');
      return;
    }

    // ---- 防抖：等用户把连发消息发完 ----
    for (let round = 0; round < 2; round++) {
      await new Promise(r => setTimeout(r, DEBOUNCE_MS));
      const rescan = collectNewMessages();
      array = rescan.array;
      humanTookOver = rescan.humanTookOver;   // 防抖期间卖家可能已亲自回复
      if (rescan.news.length > news.length) {
        news = rescan.news;
        continue;
      }
      news = rescan.news.length ? rescan.news : news;
      break;
    }

    // 防抖期间卖家可能已回复
    if (humanTookOver) {
      console.log('[自动回复] 🙋 卖家已亲自回复，跳过本轮');
      news.forEach(n => addProcessed(n.msgId));
      resolveHumanPending();
      await sendHeartbeat(array.length, '');
      return;
    }

    const main = news[news.length - 1];
    console.log(`[自动回复] 📩 新消息 x${news.length}: [${main.type}] ${(main.text || '').slice(0, 30)}`);

    let message, msgType;
    if (main.type !== 'text') {
      // 最后一条是图片/语音等 → 按类型转人工
      message = main.text || '';
      msgType = main.type;
      // 之前的文本消息作为补充上下文一并送（服务端会走转人工分流，文本仅记录）
    } else {
      const texts = news.filter(n => n.type === 'text').slice(-MAX_MERGE).map(n => n.text);
      message = texts.join('；') || main.text;
      msgType = 'text';
    }

    const result = await askServer(message, msgType);

    if (!result.ok) {
      // 失败不标记指纹 → 下轮自动重试；达到上限后自动放弃
      news.forEach(n => failureCounts.set(n.msgId, (failureCounts.get(n.msgId) || 0) + 1));
      scanError = 'ask_failed';
      console.log(`[自动回复] ❌ 服务端失败(retryable=${result.retryable})，保留待重试`);
      if (!result.retryable) news.forEach(n => addProcessed(n.msgId));
      await sendHeartbeat(array.length, scanError);
      return;
    }

    // 成功：标记这批消息已处理
    news.forEach(n => { addProcessed(n.msgId); failureCounts.delete(n.msgId); });

    const data = result.data;

    if (data.handoff) {
      // 服务端判定转人工
      if (data.reply) {
        console.log('[自动回复] 🙋 转人工话术已发送');
        const sent = await sendReply(data.reply);
        if (!sent) notifyHuman(`转人工话术未能发出，请手动回复买家`, getUserId());
      } else {
        console.log('[自动回复] 🙋 该会话待人工处理，本轮不回复');
      }
      notifyHuman(`买家 ${getUserId().replace(/^(uid|user)_/, '')} 发了${main.type === 'image' ? '图片' : '非文本消息'}，机器人已兜底，请人工跟进`, getUserId());
      lastReplyTime = Date.now();
      await sendHeartbeat(array.length, scanError);
      return;
    }

    const reply = (data.reply || '').trim();
    if (!reply) {
      console.log('[自动回复] ❌ 未生成回复');
      notifyHuman(`"${(main.text || '').slice(0, 20)}" 未生成回复，请人工处理`, getUserId());
      await sendHeartbeat(array.length, 'empty_reply');
      return;
    }

    console.log('[自动回复] 💬', reply.slice(0, 30));
    const sent = await sendReply(reply);
    if (!sent) {
      // 没找到输入框/发送失败 → 不能让用户以为已回复
      notifyHuman(`输入框未找到，"${main.text.slice(0, 20)}" 回复未发出`, getUserId());
      await sendHeartbeat(array.length, 'send_failed');
      return;
    }
    addProcessed(generateMsgId({}, 'text:' + reply.slice(0, 50)));
    lastReplyTime = Date.now();
    lastReplyKey = `${getScopeKey()}|${main.text}`;

    await sendHeartbeat(array.length, scanError);

  } catch (e) {
    console.error('[自动回复] 异常:', e.message);
    scanError = e.message;
  } finally {
    isProcessing = false;
  }
}

// ============================================================
// 输入框与发送
// ============================================================
function getInput() {
  const sels = [
    'div[contenteditable="true"]', 'textarea', 'div[class*="im-input"]',
    'div[class*="chat-input"]', 'input[class*="message"]',
    '[data-e2e*="input"]', '.message-input', '.chat-input'
  ];
  for (const s of sels) {
    try {
      const el = document.querySelector(s);
      if (el) return el;
    } catch (_) {}
  }
  return null;
}

function getSendBtn() {
  const sels = [
    'button[class*="send"]', '[class*="send-btn"]', '[class*="icon_send"]',
    '[data-e2e*="send"]', '.send-button', '[class*="send-btn"]',
    'button[aria-label*="发送"]', '[class*="icon-send"]'
  ];
  for (const s of sels) {
    try {
      const el = document.querySelector(s);
      if (el) return el;
    } catch (_) {}
  }
  return null;
}

async function sendReply(text) {
  const input = getInput();
  if (!input) {
    console.log('[自动回复] ❌ 未找到输入框');
    return false;
  }

  if (input.tagName === 'TEXTAREA' || input.tagName === 'INPUT') {
    input.value = text;
  }
  else if (input.isContentEditable) {
    input.focus();
    input.innerHTML = '';
    input.appendChild(document.createTextNode(text));
  }
  else {
    try { input.value = text; } catch (_) {}
  }

  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));

  await new Promise(r => setTimeout(r, 200 + Math.random() * 300));

  const btn = getSendBtn();
  if (btn) {
    btn.click();
    return true;
  }

  input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
  return true;
}

// ============================================================
// UI 指示器
// ============================================================
let indicator = null;

function createIndicator() {
  if (indicator) return;
  indicator = document.createElement('div');
  indicator.id = 'dy-auto-reply-indicator';
  indicator.style.cssText = `position:fixed;bottom:20px;right:20px;z-index:999999;padding:6px 12px;border-radius:20px;font-size:12px;font-family:-apple-system,sans-serif;font-weight:500;box-shadow:0 2px 10px rgba(0,0,0,0.15);cursor:pointer;`;
  indicator.title = '点击开关';
  indicator.onclick = () => {
    isAutoReplyEnabled = !isAutoReplyEnabled;
    updateUI();
    chrome.storage.local.set({ autoReplyEnabled: isAutoReplyEnabled });
    if (isAutoReplyEnabled) {
      // 用户手势内申请系统通知权限（自动申请会被浏览器拒绝）
      try {
        if (typeof Notification !== 'undefined' && Notification.permission === 'default') {
          Notification.requestPermission();
        }
      } catch (_) {}
      setTimeout(() => { markExistingMessages(); }, 1000);
    }
  };
  document.body.appendChild(indicator);
  updateUI();
}

function updateUI(tip) {
  if (!indicator) return;
  let p, label;
  if (tip) {
    p = '🙋'; label = tip;
  } else if (!holdLock) {
    p = '⚪'; label = '其他标签页接管中';
  } else {
    p = isAutoReplyEnabled ? '🟢' : '🔴';
    label = isAutoReplyEnabled ? '监听中' : '已暂停';
  }
  indicator.textContent = `${p} ${label}`;
  const on = isAutoReplyEnabled && (holdLock || !!tip);
  indicator.style.background = tip ? 'rgba(249,115,22,0.15)' : (on ? 'rgba(34,197,94,0.15)' : 'rgba(156,163,175,0.15)');
  indicator.style.color = tip ? '#ea580c' : (on ? '#16a34a' : '#6b7280');
  indicator.style.border = tip ? '1px solid rgba(249,115,22,0.4)' : (on ? '1px solid rgba(34,197,94,0.3)' : '1px solid rgba(156,163,175,0.3)');
}

// ============================================================
// MutationObserver 与路由监听
// ============================================================
function setupMutationObserver() {
  if (mutationObserver) return;

  mutationObserver = new MutationObserver((mutations) => {
    let hasNewMessages = false;

    for (const mut of mutations) {
      if (mut.addedNodes.length > 0) {
        for (const node of mut.addedNodes) {
          if (node.nodeType === Node.ELEMENT_NODE) {
            const cls = String(node.className || '');
            if (cls.includes('chat') || cls.includes('message') ||
                cls.includes('bubble') || cls.includes('content')) {
              hasNewMessages = true;
              break;
            }
          }
        }
      }
    }

    if (hasNewMessages) {
      setTimeout(() => {
        if (!isProcessing && !isRouteChanging && !isMarkingMessages) {
          checkAndReply();
        }
      }, 2000);
    }
  });

  mutationObserver.observe(document.body, {
    childList: true,
    subtree: true,
    attributes: false,
    characterData: false
  });

  console.log('[自动回复] ✅ MutationObserver 已启动');
}

function setupUrlChangeListener() {
  let lastUrl = window.location.href;

  setInterval(() => {
    const newUrl = window.location.href;
    if (newUrl !== lastUrl) {
      console.log(`[自动回复] 🔄 页面路由变化`);
      lastUrl = newUrl;

      isRouteChanging = true;

      setTimeout(() => {
        markExistingMessages();
        setTimeout(() => {
          markExistingMessages();
          setTimeout(() => {
            isRouteChanging = false;
            console.log('[自动回复] ✅ 路由变化处理完成，恢复监听');
          }, 1000);
        }, 2000);
      }, 3000);
    }
  }, 2000);

  console.log('[自动回复] ✅ 路由变化监听已启动');
}

// ============================================================
// 初始化
// ============================================================
async function init() {
  console.log('[自动回复] ✅ 初始化 v29...');

  loadProcessedMessages();

  setTimeout(() => {
    markExistingMessages();
    setTimeout(markExistingMessages, 2000);
  }, 3000);

  const result = await chrome.storage.local.get('autoReplyEnabled');
  isAutoReplyEnabled = result.autoReplyEnabled ?? false;

  initOk = true;
  createIndicator();

  setupMutationObserver();
  setupUrlChangeListener();

  setTimeout(() => {
    setInterval(checkAndReply, 6000);
  }, 5000);

  console.log(`[自动回复] ✅ 就绪 (${isAutoReplyEnabled ? '已开启' : '已暂停'})`);
  updateUI(isAutoReplyEnabled ? '监听中' : '已暂停');
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}

// ============================================================
// Popup 消息通道
// ============================================================
chrome.runtime.onMessage.addListener((req, sender, send) => {
  switch (req.action) {
    case 'toggle':
      isAutoReplyEnabled = req.enabled;
      chrome.storage.local.set({ autoReplyEnabled: isAutoReplyEnabled });
      updateUI(isAutoReplyEnabled ? '已开启' : '已暂停');
      if (isAutoReplyEnabled) {
        try {
          if (typeof Notification !== 'undefined' && Notification.permission === 'default') {
            Notification.requestPermission();
          }
        } catch (_) {}
        setTimeout(markExistingMessages, 1000);
      }
      send({ success: true });
      break;
    case 'getStatus':
      send({
        enabled: isAutoReplyEnabled, currentUser: getUserId(),
        fpCount: processedMessages.size, isPrimaryTab: holdLock, tabId: TAB_ID,
      });
      break;
    case 'replyNow':
      checkAndReply();
      send({ success: true });
      break;
    case 'getLatestMessages': {
      try {
        const els = findMessageElements();
        const msgs = Array.from(els).map(el => ({
          text: (el.textContent?.trim() || '').slice(0, 80) || `[${detectMsgType(el) || 'text'}]`,
          isSelf: !isFromOther(el),
          type: detectMsgType(el) || 'text',
        })).filter(m => m.text);
        send({ currentUser: getUserId(), messages: msgs.slice(-10) });
      } catch (_) { send({ currentUser: getUserId(), messages: [] }); }
      break;
    }
  }
});
