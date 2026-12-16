// ============================================================
// 抖音自动回复助手 - Popup Script
// 显示 LLM + BM25 + 对话历史状态
// ============================================================

const SERVER_URL = 'http://localhost:8000';

// DOM 引用
const autoToggle = document.getElementById('autoToggle');
const toggleDesc = document.getElementById('toggleDesc');
const serverStatus = document.getElementById('serverStatus');
const statusText = document.getElementById('statusText');
const replyNowBtn = document.getElementById('replyNowBtn');
const refreshBtn = document.getElementById('refreshBtn');
const messageList = document.getElementById('messageList');
const engineInfo = document.getElementById('engineInfo');
const userInfo = document.getElementById('userInfo');

// ---- 工具 ----

async function getActiveTab() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  return tabs[0];
}

async function sendToContent(action, data = {}) {
  const tab = await getActiveTab();
  if (!tab?.id) return null;
  try {
    return await chrome.tabs.sendMessage(tab.id, { action, ...data });
  } catch (e) {
    return null;
  }
}

async function checkServer() {
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 3000);
    const resp = await fetch(`${SERVER_URL}/health`, { signal: ctrl.signal });
    clearTimeout(t);

    if (resp.ok) {
      const data = await resp.json();
      return {
        connected: true,
        llm: data.engine?.llm_reply?.ready || false,
        model: data.engine?.llm_reply?.model || '-',
        rerank: data.engine?.rerank?.ready || false,
        es: data.engine?.es?.ready || false,
        bm25: data.engine?.bm25_local || false,
        kbSize: data.kb_size || 0,
        conversations: data.active_conversations || 0,
        pendingHuman: data.pending_human || 0,
        selectorAlert: data.selector_alert || false,
      };
    }
    return { connected: false };
  } catch {
    return { connected: false };
  }
}

function updateServerUI(status) {
  serverStatus.className = 'status-card';
  if (status.connected) {
    if (status.selectorAlert || status.pendingHuman > 0) {
      serverStatus.classList.add('waiting');
    } else {
      serverStatus.classList.add('connected');
    }

    const parts = [`✅ 服务器已连接`];
    if (status.llm) parts.push(`🤖 ${status.model}`);
    parts.push(`📚 ${status.kbSize}条`);
    if (status.pendingHuman > 0) parts.push(`🙋 ${status.pendingHuman}人待人工`);
    if (status.selectorAlert) parts.push(`⚠️ 连续扫不到消息，可能改版失效`);

    statusText.textContent = parts.join(' | ');

    // 更新引擎信息
    engineInfo.innerHTML = `
      <span class="engine-badge ${status.llm ? 'active' : ''}">🤖 LLM</span>
      <span class="engine-badge ${status.es ? 'active' : 'warn'}">📊 ES</span>
      <span class="engine-badge ${status.rerank ? 'active' : ''}">🎯 精排</span>
      <span class="engine-badge ${status.bm25 ? 'active' : ''}">🔤 BM25</span>
    `;
  } else {
    serverStatus.classList.add('disconnected');
    statusText.textContent = '❌ 服务器未启动 → 终端运行: python server.py';
    engineInfo.innerHTML = '<span class="engine-badge">⚠️ 离线</span>';
  }
}

async function refreshPending() {
  const title = document.getElementById('pendingTitle');
  const list = document.getElementById('pendingList');
  try {
    const resp = await fetch(`${SERVER_URL}/pending`);
    if (!resp.ok) throw new Error();
    const data = await resp.json();
    const items = data.pending || [];
    if (!items.length) {
      title.style.display = 'none';
      list.style.display = 'none';
      return;
    }
    title.style.display = '';
    list.style.display = '';
    title.textContent = `🙋 待人工处理 (${items.length})`;
    list.innerHTML = items.map(it => {
      const name = String(it.user_id || '').replace(/^(uid|user)_/, '');
      const mins = Math.floor((it.age_sec || 0) / 60);
      return `<div class="message-item">
        <span class="badge incoming">人工</span>${escapeHtml(name)} · ${escapeHtml(it.reason || '')}
        ${it.snippet ? '· "' + escapeHtml(it.snippet.slice(0, 24)) + '"' : ''}
        <span style="color:var(--text-secondary);font-size:11px">${mins}分钟前</span>
        <button class="btn btn-secondary resolve-btn" data-uid="${encodeURIComponent(it.user_id)}"
          style="flex:0;padding:2px 8px;font-size:11px;margin-left:6px">已处理</button>
      </div>`;
    }).join('');
  } catch {
    title.style.display = 'none';
    list.style.display = 'none';
  }
}

async function resolvePending(uid, btn) {
  try {
    await fetch(`${SERVER_URL}/pending/resolve?user_id=${encodeURIComponent(uid)}`, { method: 'POST' });
    btn.textContent = '✓';
    btn.disabled = true;
    setTimeout(refreshPending, 400);
  } catch {
    btn.textContent = '失败';
  }
}

document.addEventListener('click', (e) => {
  const btn = e.target.closest?.('.resolve-btn');
  if (!btn) return;
  const raw = btn.dataset.uid;
  if (!raw) return;
  resolvePending(decodeURIComponent(raw), btn);
});

async function refreshMessages() {
  const resp = await sendToContent('getLatestMessages');
  if (!resp?.messages?.length) {
    messageList.innerHTML = '<div class="empty-state">暂无消息</div>';
    return;
  }

  // 更新当前用户信息
  if (resp.currentUser) {
    userInfo.textContent = `👤 ${resp.currentUser.replace('user_', '').replace('anon_', '匿名')}`;
  }

  messageList.innerHTML = resp.messages.slice(-8).reverse().map(msg => {
    const badge = msg.isSelf
      ? '<span class="badge outgoing">我</span>'
      : '<span class="badge incoming">TA</span>';
    return `<div class="message-item">${badge}${escapeHtml(msg.text)}</div>`;
  }).join('');
}

function escapeHtml(t) {
  const d = document.createElement('div');
  d.textContent = t;
  return d.innerHTML;
}

async function updateToggleStatus() {
  const resp = await sendToContent('getStatus');
  if (resp) {
    autoToggle.checked = resp.enabled;
    toggleDesc.textContent = resp.enabled ? '自动回复已开启' : '点击开启自动回复';
  }
}

// ---- 事件 ----

autoToggle.addEventListener('change', async () => {
  const enabled = autoToggle.checked;
  toggleDesc.textContent = enabled ? '自动回复已开启' : '点击开启自动回复';
  await sendToContent('toggle', { enabled });
  chrome.storage.local.set({ autoReplyEnabled: enabled });
});

replyNowBtn.addEventListener('click', async () => {
  replyNowBtn.textContent = '⏳ 处理中...';
  replyNowBtn.disabled = true;

  const resp = await sendToContent('replyNow');
  if (resp?.success) {
    setTimeout(refreshMessages, 1500);
  } else {
    statusText.textContent = '⚠️ 未找到可回复的新消息';
    setTimeout(() => {
      const el = document.getElementById('serverStatus');
      el.className = 'status-card connected';
    }, 2000);
  }

  setTimeout(() => {
    replyNowBtn.textContent = '⚡ 立即回复';
    replyNowBtn.disabled = false;
  }, 1500);
});

refreshBtn.addEventListener('click', () => {
  refreshMessages();
  refreshPending();
});

// ---- 启动 ----

async function init() {
  const serverInfo = await checkServer();
  updateServerUI(serverInfo);

  const result = await chrome.storage.local.get('autoReplyEnabled');
  autoToggle.checked = result.autoReplyEnabled ?? false;
  await sendToContent('toggle', { enabled: autoToggle.checked });
  toggleDesc.textContent = autoToggle.checked ? '自动回复已开启' : '点击开启自动回复';

  await refreshMessages();
  await refreshPending();
}

document.addEventListener('DOMContentLoaded', init);
