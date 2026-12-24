const state = {
  config: null,
  hasRcloneClientSecret: false,
  applioPresets: {},
  formantPresets: {},
  uvrChoices: {},
  status: null,
  activeJob: null,
  recentJobs: [],
  jobProgress: { percent: null, detail: "" },
  progressCtx: { kind: "", stagePos: 0, stageTotal: 3, groupPos: 0, groupTotal: 1 },
  activeBatch: "",
  selectSeq: 0,
  loadingBatchDetail: false,
  batchDetailAbort: null,
  batchDetailTarget: "",
  refreshBatchesSeq: 0,
  refreshBatchesAbort: null,
  hasUnsavedGrouping: false,
  savingGrouping: false,
  inFlightAction: false,
  openingDriveFolder: false,
  batches: [],
  looseMusicFiles: [],
  pendingExternalDriveRefresh: { armed: false, leftPage: false, targetBatch: "" },
  dryVocals: [],
  genderAssignments: {},
  prevGroupCounts: { female: null, male: null },
  applioModels: [],
  modelsLoadedOnce: false,
  hfInspect: null,
  hfSelectedFiles: new Set(),
  hfFolderFilter: "",
  hfInspectLoading: false,
  hfInspectTargetUrl: "",
  hfInspectSource: "",
  hfInspectSeq: 0,
  hfInspectCache: new Map(),
  selectedHfQuickRepo: "",
  lastConfigHfRepo: "",
  settingsHfReposDraft: [],
  settingsHfDefaultUrl: "",
  settingsHfEditIdx: -1,
  oauthJsonReadSeq: 0,
  autoOpenedEmptyImport: false,
  autoOpenedEmptyUpload: false,
  outputs: [],
  autoLoadedOnce: false,
  lastDriveEmail: "",
  lastDriveTokenFp: "",
  lastDriveAuthEpoch: null,
  lastColabEmail: "",
  colabQuota: null,
  quotaFetching: false,
  quotaFetchSeq: 0,
  lastQuotaFetchAt: 0,
  quotaPollTimer: null,
  quotaStartupRetryTimer: null,
  pendingWorkspaceReload: false,
  sseConnectedOnce: false,
  syncedSucceededJobs: new Set(),
  pendingApplioAutoStopSave: null,
  gpuIdleRemaining: null,
  lastKeepaliveSentAt: 0,
  authWatch: {
    key: "",
    kind: "",
    url: "",
    message: "",
    autoProbeRemaining: 0,
    minimized: false,
    openedAt: 0,
    linkClicked: false,
    leftPage: false,
    countdownTimer: null,
    countdownLeft: 0,
    submitting: false,
    autoPaused: false,
    generation: 0,
    previousFocus: null,
  },
};

const $ = (id) => document.getElementById(id);
const dryKey = (f) => f.rel_path || f.filename;

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function extractSongTitle(filename) {
  const noExt = String(filename || "").replace(/\.[^.]+$/, "");
  const clean = noExt
    .replace(/_\((?:vocals?|instrumental|backing|other|noreverb|no reverb|reverb|dry)\).*$/i, "")
    .replace(/_output$/i, "")
    .trim();
  return clean || noExt;
}

function numVal(id, fallback) {
  const el = $(id);
  if (!el) return fallback;
  const v = parseFloat(el.value);
  return Number.isFinite(v) ? v : fallback;
}

function resetProgressCtx(kind = "", stageTotal = 3, groupTotal = 1) {
  state.progressCtx = {
    kind,
    stagePos: 0,
    stageTotal: Math.max(1, stageTotal || 3),
    groupPos: 0,
    groupTotal: Math.max(1, groupTotal || 1),
  };
}

function toast(msg, kind = "ok") {
  const box = $("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${kind === "err" ? "toast-err" : "toast-ok"}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

const CLIENT_ID = (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function")
  ? crypto.randomUUID()
  : `tab-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

async function api(url, opts = {}) {
  const headers = new Headers(opts.headers || {});
  headers.set("X-Requested-With", "ai-cover-console");
  headers.set("X-Client-Id", CLIENT_ID);
  const res = await fetch(url, { ...opts, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    let errMsg = data.error;
    if (Array.isArray(data.detail)) {
      errMsg = data.detail
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object") {
            const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
            return loc ? `${loc}: ${item.msg || JSON.stringify(item)}` : (item.msg || JSON.stringify(item));
          }
          return String(item);
        })
        .filter(Boolean)
        .join("；");
    } else if (typeof data.detail === "string") {
      errMsg = data.detail;
    } else if (data.detail && typeof data.detail === "object") {
      errMsg = data.detail.message || data.detail.msg || JSON.stringify(data.detail);
    }
    throw new Error(errMsg || `请求失败 (${res.status})`);
  }
  return data;
}

const RCLONE_SPAM_RE = /INFO\s*:\s*([0-9.]+\s*\w+\s*\/\s*[0-9.]+\s*\w+),\s*(\d+)%,\s*([^,]+),\s*ETA\s*(\S+)/;
const TQDM_BAR_RE = /^(?:([^:]+):\s*)?(\d+)%\|[^|]*\|\s*(.+)$/;
const STAGE_RE = /\[阶段\s*(\d)\/3\]\s*(.+?)\s*=*$/;
const APPLIO_GROUP_RE = /开始推理\s*\[(女声|男声)批\]\s*\((\d+)\s*首\)/;
const SONG_STEP_RE = /\[(\d+)\/(\d+)\]\s*(正在处理|正在推理|Google Drive 原生直传):\s*(.+)/;

function updateJobProgress(percent, detail) {
  if (typeof percent === "number" && Number.isFinite(percent)) {
    state.jobProgress.percent = Math.max(0, Math.min(100, Math.round(percent)));
  }
  if (detail) state.jobProgress.detail = detail;
  renderJobCard();
}

function renderJobCard() {
  const job = state.activeJob;
  const card = $("jobStatusCard");
  const pill = $("jobResultPill");
  const timeEl = $("jobTimeText");
  const titleEl = $("jobCardTitle");
  const fill = $("jobProgressFill");
  const detailEl = $("jobProgressDetail");
  const authRow = $("jobAuthActionRow");

  fill.classList.remove("indeterminate");
  if (authRow) authRow.classList.add("hidden");
  if (!job) {
    card.className = "job-card job-idle";
    pill.className = "job-pill pill-idle";
    pill.textContent = "空闲";
    timeEl.textContent = "-";
    titleEl.textContent = "等待开始任务";
    fill.style.width = "0%";
    detailEl.textContent = "执行任意步骤后，这里会明确显示 进行中 / 成功 / 失败 与实时进度。";
    return;
  }

  titleEl.textContent = job.title || "任务";
  timeEl.textContent = job.finished_at ? `${job.created_at} → ${job.finished_at}` : `开始于 ${job.created_at}`;

  if (job.status === "running") {
    const pendingAuth = state.status?.pending_auth;
    if (pendingAuth && pendingAuth.url) {
      card.className = "job-card job-warn";
      pill.className = "job-pill pill-warn";
      pill.textContent = "⏸ 等待浏览器授权";
      fill.classList.add("indeterminate");
      detailEl.textContent =
        pendingAuth.kind === "drive"
          ? "正在等待浏览器完成 Google Drive 挂载授权，授权后切回本页会自动继续。"
          : "正在等待浏览器完成 Google 账号授权，完成后继续执行。";
      if (authRow) authRow.classList.remove("hidden");
    } else {
      card.className = "job-card job-running";
      pill.className = "job-pill pill-running";
      pill.textContent = state.jobProgress.percent != null ? `⏳ 进行中 ${state.jobProgress.percent}%` : "⏳ 进行中";
      if (state.jobProgress.percent != null) {
        fill.style.width = `${Math.max(4, Math.min(100, state.jobProgress.percent))}%`;
      } else {
        fill.classList.add("indeterminate");
      }
      detailEl.textContent = state.jobProgress.detail || "正在执行，请稍候...";
    }
  } else if (job.status === "succeeded") {
    const partial = !!job.result?.partial_failure;
    if (partial) {
      card.className = "job-card job-warn";
      pill.className = "job-pill pill-warn";
      pill.textContent = `⚠️ 部分完成（失败 ${job.result.failed_count || 1} 首）`;
      fill.style.width = "100%";
      const fnames = (job.result.failed_files || []).slice(0, 3).map(extractSongTitle).join("、");
      detailEl.textContent = fnames ? `以下歌曲处理失败：${fnames}，请查看下方日志。` : "有部分歌曲处理失败，请查看下方日志。";
    } else {
      card.className = "job-card job-succeeded";
      pill.className = "job-pill pill-succeeded";
      pill.textContent = "✅ 已成功";
      fill.style.width = "100%";
      detailEl.textContent = "该步骤已全部成功完成，可按顶部引导继续下一步。";
    }
  } else if (job.status === "cancelled") {
    card.className = "job-card job-cancelled";
    pill.className = "job-pill pill-cancelled";
    pill.textContent = "⏹ 已取消";
    fill.style.width = "0%";
    detailEl.textContent = job.error || "任务已被手动终止。";
  } else {
    card.className = "job-card job-failed";
    pill.className = "job-pill pill-failed";
    pill.textContent = "❌ 失败";
    fill.style.width = "100%";
    detailEl.textContent = job.error || "执行出错，请查看下方红色报错日志。";
  }
}

function renderRecentJobs() {
  const box = $("recentJobsBox");
  const list = $("recentJobsList");
  if (!state.recentJobs || !state.recentJobs.length) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  list.innerHTML = "";
  for (const j of state.recentJobs.slice(0, 6)) {
    const row = document.createElement("div");
    row.className = "recent-job-row";
    let bTxt = "⏳ 进行中", bCls = "badge-run";
    if (j.status === "succeeded") {
      if (j.result?.partial_failure) { bTxt = "⚠️ 部分完成"; bCls = "badge-run"; }
      else { bTxt = "✅ 成功"; bCls = "badge-ok"; }
    }
    else if (j.status === "failed") { bTxt = "❌ 失败"; bCls = "badge-err"; }
    else if (j.status === "cancelled") { bTxt = "⏹ 取消"; bCls = "badge-cancel"; }
    row.innerHTML = `<span class="recent-job-badge ${bCls}">${bTxt}</span><span class="recent-job-title" title="${escapeHtml(j.title)}">${escapeHtml(j.title)}</span><span class="job-time">${escapeHtml(j.finished_at || j.created_at || "")}</span>`;
    list.appendChild(row);
  }
}

function upsertRecentJob(job) {
  if (!job || !job.id) return;
  const idx = state.recentJobs.findIndex((x) => x.id === job.id);
  if (idx >= 0) state.recentJobs[idx] = job;
  else state.recentJobs.unshift(job);
  state.recentJobs = state.recentJobs.slice(0, 8);
  renderRecentJobs();
}

function appendLog(entry, isReplay = false) {
  const msg = entry.message || "";
  // Filter repetitive transfer / tqdm progress lines from DOM log stream
  const mRclone = RCLONE_SPAM_RE.exec(msg);
  if (mRclone) {
    if (!isReplay) {
      const [, transferred, pct, speed, eta] = mRclone;
      updateJobProgress(Number(pct), `传输中：${transferred} (${pct}%) · ${speed.trim()} · 剩余 ${eta}`);
    }
    return;
  }
  if (msg.includes("Copied (new)")) {
    return;
  }
  const mTqdm = TQDM_BAR_RE.exec(msg.trim());
  if (mTqdm) {
    if (!isReplay) {
      const [, label, pct, stats] = mTqdm;
      updateJobProgress(null, `${(label || "处理中").trim()} (${pct}%) · ${stats.trim()}`);
    }
    return;
  }

  if (!isReplay && state.activeJob && state.activeJob.status === "running") {
    const mStage = STAGE_RE.exec(msg);
    if (mStage) {
      const stNum = Number(mStage[1]);
      if (state.progressCtx.stageTotal === 3 && stNum >= 1 && stNum <= 3) {
        state.progressCtx.stagePos = stNum;
      } else {
        state.progressCtx.stagePos += 1;
      }
      const pos = Math.min(state.progressCtx.stagePos, state.progressCtx.stageTotal);
      const pct = Math.round(15 + ((pos - 1) / state.progressCtx.stageTotal) * 80);
      updateJobProgress(pct, `阶段 ${mStage[1]}/3：${mStage[2].trim()}`);
    }
    const mGroup = APPLIO_GROUP_RE.exec(msg);
    if (mGroup) {
      state.progressCtx.groupPos += 1;
      const pos = Math.min(state.progressCtx.groupPos, state.progressCtx.groupTotal);
      const pct = Math.round(15 + ((pos - 1) / state.progressCtx.groupTotal) * 80);
      updateJobProgress(pct, `正在推理 ${mGroup[1]}批（共 ${mGroup[2]} 首）...`);
    }
    const mSong = SONG_STEP_RE.exec(msg);
    if (mSong) {
      const cur = Number(mSong[1]), tot = Math.max(1, Number(mSong[2]));
      const action = mSong[3];
      const songTitle = extractSongTitle(mSong[4].trim());
      if (action === "正在处理") {
        const sPos = Math.max(1, state.progressCtx.stagePos || 1);
        const sTot = Math.max(sPos, state.progressCtx.stageTotal || 3);
        const pct = Math.round(15 + (((sPos - 1) + (cur - 0.5) / tot) / sTot) * 82);
        updateJobProgress(pct, `分离 (${cur}/${tot})：${songTitle}`);
      } else if (action === "正在推理") {
        const gPos = Math.max(1, state.progressCtx.groupPos || 1);
        const gTot = Math.max(gPos, state.progressCtx.groupTotal || 1);
        const pct = Math.round(15 + (((gPos - 1) + (cur - 0.5) / tot) / gTot) * 82);
        updateJobProgress(pct, `翻唱推理 (${cur}/${tot})：${songTitle}`);
      } else {
        const pct = Math.round(((cur - 1) / tot) * 100);
        updateJobProgress(pct, `直传 (${cur}/${tot})：${songTitle}`);
      }
    }
    if (msg.includes("正在申请 Colab 会话")) {
      updateJobProgress(4, "正在向 Google Colab 申请 T4 GPU 运行时...");
    } else if (msg.includes("Mounted at /content/drive")) {
      updateJobProgress(10, "Google Drive 挂载成功，准备执行模型...");
    } else if (msg.includes("正在创建 UVR 独立") || msg.includes("正在创建 Applio")) {
      updateJobProgress(14, "首次运行：正在 Colab 安装 Python 3.12 依赖环境（约 1~2 分钟）...");
    } else if (msg.includes("正在加载模型")) {
      updateJobProgress(null, msg.trim());
    }
  }

  const stream = $("logStream");
  const line = document.createElement("div");
  const isDone = msg.startsWith("=== 任务完成:");
  line.className = `log-line level-${entry.level || "info"}${isDone ? " milestone-done" : ""}`;
  const ts = document.createElement("span");
  ts.className = "ts";
  ts.textContent = `[${entry.ts || ""}]`;
  line.appendChild(ts);
  line.appendChild(document.createTextNode(msg));
  stream.appendChild(line);
  if (stream.childElementCount > 1500) stream.removeChild(stream.firstChild);
  stream.scrollTop = stream.scrollHeight;
}

function populateSelect(el, items, selectedValue) {
  el.innerHTML = "";
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = item.value;
    opt.textContent = item.label;
    if (item.value === selectedValue) opt.selected = true;
    el.appendChild(opt);
  }
}

function getBatchObj() {
  return state.batches.find((b) => b.name === state.activeBatch) || null;
}

function countAssigned() {
  let female = 0, male = 0, skip = 0;
  for (const f of state.dryVocals) {
    const g = state.genderAssignments[dryKey(f)] || "unassigned";
    if (g === "female") female++;
    else if (g === "male") male++;
    else skip++;
  }
  return { female, male, skip };
}

function updateGuideAndFocus() {
  const st = state.status;
  const running = !!(state.activeJob && state.activeJob.status === "running");
  const badge = $("guideBadge");
  const title = $("guideTitle");
  const desc = $("guideDesc");
  const actions = $("guideActions");
  actions.innerHTML = "";

  // Clear highlights
  for (const cid of ["cardBatch", "cardUvr", "cardGender", "cardApplio"]) {
    $(cid).classList.remove("card-focus");
  }
  for (const n of [1, 2, 3, 4]) {
    $(`circle${n}`).className = "step-circle";
  }

  const addGuideBtn = (label, cls, onClick) => {
    const btn = document.createElement("button");
    btn.className = `btn ${cls} btn-sm`;
    btn.textContent = label;
    btn.disabled = running || state.savingGrouping;
    btn.onclick = onClick;
    actions.appendChild(btn);
  };

  if (!st) {
    badge.textContent = "检测中";
    title.textContent = "正在检测连接状态...";
    desc.textContent = "请稍候，正在读取当前 Google 账号与 Colab 运行时状态。";
    return;
  }

  if (st.pending_auth) {
    badge.textContent = "等待授权";
    if (st.pending_auth.kind === "rclone") {
      title.textContent = "请在弹出的浏览器页面点“允许”授权 Google Drive";
      desc.textContent = "看到 Success! 后会自动完成，无需复制任何授权码。";
    } else if (st.pending_auth.kind === "oauth") {
      title.textContent = "请在下方蓝色框完成 Colab Google 账号登录";
      desc.textContent = "粘贴页面显示的授权码提交即可。";
    } else {
      title.textContent = "Colab GPU 挂载云盘授权：在浏览器点“允许”后，点下方【2. 我已允许，继续挂载】";
      desc.textContent = "每次新开 GPU 仅需确认这一次，后续 UVR 和 Applio 复用同一 GPU。";
    }
    return;
  }

  if (running) {
    badge.textContent = "执行中";
    title.textContent = state.activeJob.title;
    desc.textContent = "正在自动执行，可在右侧查看实时网速或 GPU 进度。";
    return;
  }

  const driveInstalled = st?.gdrive?.installed !== false;
  if (!driveInstalled) {
    badge.textContent = "缺少组件";
    title.textContent = "尚未安装 rclone（Google Drive 0 GPU 直连组件）";
    desc.textContent = "点击右侧即可自动从官网下载 rclone.exe 到项目 bin/ 目录；如需代理请先点“先配代理”填写本地 HTTP 代理。";
    addGuideBtn("一键下载官方 rclone", "btn-primary", installRcloneTool);
    addGuideBtn("⚙ 先配代理", "btn-secondary", () => openSettingsModal("cfgProxy"));
    return;
  }

  const driveOk = !!st?.gdrive?.connected;
  if (!driveOk) {
    if (st?.gdrive?.checking) {
      badge.textContent = "检测中";
      title.textContent = "正在验证 Google 云盘直连...";
      desc.textContent = "正在测试 rclone 连接状态与剩余容量，请稍候。";
      return;
    }
    if (st?.gdrive?.error) {
      badge.textContent = "连接异常";
      title.textContent = "Google 云盘直连失败（请检查代理或网络）";
      desc.textContent = st.gdrive.error;
      addGuideBtn("⚙ 检查代理", "btn-primary", () => openSettingsModal("cfgProxy"));
      addGuideBtn("重试连接", "btn-secondary", () => refreshStatus(true));
      addGuideBtn("重新授权", "btn-ghost", () => $("btnDriveAuth").click());
      return;
    }
    badge.textContent = "先连云盘";
    title.textContent = "先点击【连接 Google 云盘】（0 GPU 直连）";
    desc.textContent = "授权一次后，浏览批次、直传无损歌曲、分男女声、扫模型、下成品全部无需开 GPU。";
    addGuideBtn("连接 Google 云盘", "btn-primary", () => $("btnDriveAuth").click());
    return;
  }

  if (st && st.installed === false) {
    badge.textContent = "缺少组件";
    title.textContent = "云盘已就绪，还缺少 google-colab-cli（Colab GPU 算力组件）";
    desc.textContent = "点击右侧按钮将通过 uv 一键安装 google-colab-cli，装完即可登录 Google 账号使用 T4 GPU。";
    addGuideBtn("一键安装 colab-cli", "btn-primary", installColabTool);
    return;
  }

  if (!st?.checking && !st?.logged_in && st?.error) {
    badge.textContent = "连接异常";
    title.textContent = "Colab 连接失败（请检查代理或网络）";
    desc.textContent = st.error;
    addGuideBtn("⚙ 检查代理", "btn-primary", () => openSettingsModal("cfgProxy"));
    addGuideBtn("重试连接", "btn-secondary", () => refreshStatus(true));
    addGuideBtn("重新登录", "btn-ghost", () => $("btnLogin").click());
    return;
  }

  if (!st?.logged_in && !st?.checking) {
    badge.textContent = "登录 Colab";
    title.textContent = "云盘已就绪，请再登录 Colab 账号以便跑 GPU 分离/翻唱";
    desc.textContent = "请使用与 Google 云盘一致的账号。";
    addGuideBtn("登录 Colab 账号", "btn-primary", () => $("btnLogin").click());
    return;
  }

  const hw = (st.session_hardware || "").toUpperCase();
  if (st.session_active && hw === "CPU") {
    badge.textContent = "硬件提醒";
    title.textContent = "当前是 CPU 会话，跑音频模型会非常慢";
    desc.textContent = "建议点“释放 GPU”后让分离/翻唱自动申请 T4 GPU。";
    addGuideBtn("释放 CPU 会话", "btn-danger", () => $("btnStopSession").click());
    return;
  }

  const batch = getBatchObj();
  if (!state.activeBatch || !batch) {
    badge.textContent = "第 1 步";
    title.textContent = "先在下方点选一个云盘批次（或直传新歌）";
    desc.textContent = "你可以手动传歌到云盘 music/<批次名>/ 再点“刷新列表”，或展开下方直接高速上传（0 GPU）。";
    $("cardBatch").classList.add("card-focus");
    $("circle1").classList.add("active");
    addGuideBtn("刷新云盘批次", "btn-primary", () => refreshBatches(false));
    return;
  }

  $("circle1").classList.add("done");

  if (state.loadingBatchDetail) {
    badge.textContent = "加载中";
    title.textContent = `正在读取批次「${batch.name}」的干音与成品详情...`;
    desc.textContent = "0 GPU 直连 Google Drive 查询中，请稍候。";
    return;
  }

  const actualOutCount = state.outputs.length || (batch.summary_only ? (batch.has_output ? 1 : 0) : (batch.output_count || 0));
  const actualDryTotal = state.dryVocals.length || (batch.dereverb_total || 0);
  const musicCount = batch.summary_only ? (batch.has_music ? 1 : 0) : (batch.music_count || 0);
  const { female, male } = countAssigned();
  const savedFemale = state.dryVocals.filter((f) => f.group === "female").length;
  const savedMale = state.dryVocals.filter((f) => f.group === "male").length;
  const savedGrouped = state.dryVocals.length ? (savedFemale + savedMale) : ((batch.dereverb_female || 0) + (batch.dereverb_male || 0));

  if (actualOutCount > 0) {
    const hasUnseparated = !batch.summary_only && musicCount > actualDryTotal;
    const hasRemainingGrouped = !batch.summary_only && savedGrouped > actualOutCount;
    $("circle2").classList.add(hasUnseparated ? "active" : "done");
    $("circle3").classList.add(state.hasUnsavedGrouping ? "active" : "done");
    $("circle4").classList.add(hasRemainingGrouped ? "active" : "done");

    if (hasUnseparated) {
      badge.textContent = "部分完成";
      title.textContent = `「${batch.name}」已有 ${actualOutCount} 首成品，另有新原曲待分离（原曲 ${musicCount} / 干音 ${actualDryTotal}）`;
      desc.textContent = "可直接下载已有成品，也可继续三段分离处理新增歌曲（断点续跑不重复跑旧歌）。";
      addGuideBtn("高速直下已有成品", "btn-success", downloadOutputs);
      addGuideBtn("继续三段分离", "btn-primary", runUvr);
      return;
    }
    if (state.hasUnsavedGrouping) {
      badge.textContent = "待保存分组";
      title.textContent = `「${batch.name}」分组有未保存修改 → 点【保存分组】同步到云盘`;
      desc.textContent = "已有成品不受影响，保存分组后即可继续翻唱其余歌曲。";
      $("cardGender").classList.add("card-focus");
      addGuideBtn("保存当前分组", "btn-primary", saveGenderGrouping);
      addGuideBtn("高速直下已有成品", "btn-success", downloadOutputs);
      return;
    }
    if (hasRemainingGrouped) {
      badge.textContent = "部分完成";
      title.textContent = `「${batch.name}」已产出 ${actualOutCount}/${savedGrouped} 首成品，仍有分组待翻唱`;
      desc.textContent = "可先下载已完成成品，或在第 4 步核对参数后继续翻唱剩余歌曲（自动跳过已产出成品）。";
      $("cardApplio").classList.add("card-focus");
      addGuideBtn("继续翻唱剩余歌曲", "btn-primary", runApplio);
      addGuideBtn("高速直下已有成品", "btn-success", downloadOutputs);
      return;
    }

    badge.textContent = "已完成";
    title.textContent = `「${batch.name}」已生成 ${state.outputs.length || actualOutCount} 首翻唱成品！`;
    desc.textContent = `可直接点右侧 4 线程高速直下到本地（0 GPU），也可去 Google Drive 的 推理后音频/${batch.name}/ 查看。`;
    addGuideBtn("高速直下到本地", "btn-success", downloadOutputs);
    if (st.session_active) {
      addGuideBtn("释放 GPU", "btn-danger", () => $("btnStopSession").click());
    }
    return;
  }

  if (actualDryTotal === 0) {
    const emptyBatch = !batch.summary_only && musicCount === 0 && (batch.vocal_count || 0) === 0 && (batch.deharmony_count || 0) === 0;
    if (emptyBatch) {
      const hasSubdirs = Array.isArray(batch.music_subdirs) && batch.music_subdirs.length > 0;
      const hasArchives = Array.isArray(batch.music_archives) && batch.music_archives.length > 0;
      badge.textContent = "空批次";
      $("cardBatch").classList.add("card-focus");
      $("circle1").classList.add("active");
      if (hasSubdirs || hasArchives) {
        const subHint = hasSubdirs ? `子文件夹（${batch.music_subdirs.slice(0, 2).join("、")}等）` : "";
        const arcHint = hasArchives ? `压缩包（${batch.music_archives.slice(0, 2).join("、")}等）` : "";
        const det = [subHint, arcHint].filter(Boolean).join("和");
        title.textContent = `批次「${batch.name}」根目录暂无音频（检测到${det}）`;
        desc.textContent = "当前工作流仅扫描批次根目录 music/<批次名>/ 下的音频文件，不会递归扫描子目录或自动解压；请整理到批次根目录后刷新。";
        addGuideBtn("打开该批次云盘目录 ↗", "btn-primary", () => {
          openDriveFolderInNewTab({ kind: "music_batch", batch_name: batch.name, create_if_missing: false }, batch.name);
        });
      } else {
        title.textContent = `批次「${batch.name}」还没有原曲文件`;
        desc.textContent = "请先在第 1 步展开上传框传歌到该批次，或手动上传到 Google Drive 后点刷新。";
        addGuideBtn("上传歌曲到此批次", "btn-primary", () => {
          $("uploadSongsDetails").open = true;
          $("uploadBatchName").value = batch.name;
          $("cardBatch").scrollIntoView({ behavior: "smooth", block: "start" });
        });
      }
      return;
    }
    badge.textContent = "第 2 步";
    title.textContent = `已选「${batch.name}」（${batch.music_count} 首原曲）→ 点【开始三段分离】`;
    desc.textContent = "若尚未启动 T4 GPU 会自动申请并挂载云盘；依次跑完 1297 → 去和声 → 去混响。";
    $("cardUvr").classList.add("card-focus");
    $("circle2").classList.add("active");
    addGuideBtn("开始三段分离", "btn-primary", runUvr);
    return;
  }

  $("circle2").classList.add("done");

  if (savedGrouped === 0 || state.hasUnsavedGrouping) {
    badge.textContent = "第 3 步";
    title.textContent = state.hasUnsavedGrouping
      ? `「${batch.name}」男/女声分组有未保存修改 → 点【保存分组】`
      : `「${batch.name}」已有 ${actualDryTotal} 首干音 → 勾选男/女声并点【保存分组】`;
    desc.textContent = "直接云端秒移文件夹，0 流量 0 GPU 消耗。";
    $("cardGender").classList.add("card-focus");
    $("circle3").classList.add("active");
    if (female + male > 0 || state.hasUnsavedGrouping) {
      addGuideBtn("保存当前分组", "btn-primary", saveGenderGrouping);
    }
    return;
  }

  $("circle3").classList.add("done");
  if (state.modelsLoadedOnce && state.applioModels.length === 0) {
    badge.textContent = "缺少模型";
    title.textContent = "云盘 ApplioBackup 暂无 AI 翻唱模型 → 先导入模型";
    desc.textContent = "可在第 4 步粘贴 Hugging Face 地址用 Colab 直拉到云盘，或直接上传本地 .pth / .index。";
    $("cardApplio").classList.add("card-focus");
    $("circle4").classList.add("active");
    addGuideBtn("导入翻唱模型", "btn-primary", () => {
      $("modelImportDetails").open = true;
      $("cardApplio").scrollIntoView({ behavior: "smooth", block: "start" });
      $("hfRepoUrl").focus();
    });
    return;
  }
  const dispF = savedFemale || (batch.dereverb_female || 0);
  const dispM = savedMale || (batch.dereverb_male || 0);
  badge.textContent = "第 4 步";
  title.textContent = `分组完成（${dispF} 女 / ${dispM} 男）→ 选 AI 模型并确认 M to F / Pitch`;
  desc.textContent = "核对无误后点【确认并开始翻唱】（未启 GPU 会自动拉起 T4），成品存入 推理后音频/" + batch.name;
  $("cardApplio").classList.add("card-focus");
  $("circle4").classList.add("active");
  addGuideBtn("确认并开始翻唱", "btn-primary", runApplio);
}

function clearAuthWatchTimers() {
  if (state.authWatch.countdownTimer) {
    clearInterval(state.authWatch.countdownTimer);
    state.authWatch.countdownTimer = null;
  }
  state.authWatch.countdownLeft = 0;
}

function resetAuthWatch() {
  clearAuthWatchTimers();
  state.authWatch.generation += 1;
  state.authWatch.key = "";
  state.authWatch.kind = "";
  state.authWatch.url = "";
  state.authWatch.message = "";
  state.authWatch.autoProbeRemaining = 0;
  state.authWatch.minimized = false;
  state.authWatch.openedAt = 0;
  state.authWatch.linkClicked = false;
  state.authWatch.leftPage = false;
  state.authWatch.submitting = false;
  state.authWatch.autoPaused = false;
  state.authWatch.previousFocus = null;
}

function setAuthModalBackgroundInert(isInert) {
  const shell = typeof document.querySelector === "function" ? document.querySelector(".app-shell") : null;
  if (shell) shell.inert = !!isInert;
}

function isFocusableElement(el) {
  if (!el || typeof el.focus !== "function" || el.disabled) return false;
  if (el.isConnected === false) return false;
  if (typeof el.closest === "function" && el.closest(".hidden")) return false;
  return true;
}

function syncAuthAutoUI() {
  const aw = state.authWatch;
  const pairs = [
    [$("authAutoBox"), $("authAutoText"), $("authAutoActions")],
    [$("authAutoBoxQuick"), $("authAutoTextQuick"), $("authAutoActionsQuick")],
  ];
  const submitBtn = $("btnSubmitAuth");
  const submitQuick = $("btnSubmitAuthQuick");
  if (submitBtn) submitBtn.disabled = aw.submitting;
  if (submitQuick) submitQuick.disabled = aw.submitting;

  if (!aw.key || aw.kind === "oauth") {
    for (const [box, , actions] of pairs) {
      if (box) box.classList.add("hidden");
      if (actions) actions.classList.add("hidden");
    }
    return;
  }

  let msgText = "";
  let showActions = false;
  if (aw.kind === "rclone") {
    msgText = aw.openedAt
      ? "🔍 已打开 Google 授权页，点击“允许”后将自动回调完成，无需手动提交。"
      : "点击下方按钮打开 Google 授权页并点“允许”，授权完成后窗口会自动关闭。";
  } else if (aw.submitting) {
    msgText = "⏳ 正在校验 Google Drive 授权并继续挂载，请稍候...";
  } else if (aw.countdownTimer && aw.countdownLeft > 0) {
    msgText = `⏱ 检测到你已返回控制台，${aw.countdownLeft} 秒后自动校验授权并继续挂载...`;
    showActions = true;
  } else if (aw.autoPaused) {
    msgText = "已暂停本次自动检测，完成授权后请点击下方【2. 我已在浏览器点允许，继续挂载】。";
  } else if (aw.autoProbeRemaining <= 0) {
    msgText = "请确认已在浏览器完成授权，然后点击下方【2. 我已在浏览器点允许，继续挂载】。";
  } else if (aw.linkClicked) {
    msgText = "🔍 已打开 Google 授权页：在浏览器点击“允许”并切回本页后，程序将自动继续挂载。";
  } else if (aw.openedAt) {
    msgText = "✨ 浏览器若已自动打开授权页，点击“允许”并切回本页即可自动继续；若未弹出，请点下方按钮 1 打开。";
  } else {
    msgText = "✨ 打开授权页完成“允许”后切回本页，程序会自动检测并继续挂载，无需手动返回点确认。";
  }

  for (const [box, text, actions] of pairs) {
    if (box) box.classList.remove("hidden");
    if (text) text.textContent = msgText;
    if (actions) actions.classList.toggle("hidden", !showActions);
  }
}

async function submitAuthConfirmation(auto = false) {
  const aw = state.authWatch;
  if (aw.submitting) return;
  clearAuthWatchTimers();
  const input = $("authCodeInput");
  const val = (!auto && input && !input.classList.contains("hidden")) ? input.value : "";
  const promptId = aw.key && aw.key.startsWith("drive-") ? aw.key : "";
  const submitGen = aw.generation;
  aw.submitting = true;
  syncAuthAutoUI();
  try {
    const res = await api("/api/auth/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ value: val, auto: !!auto, prompt_id: promptId }),
    });
    if (aw.generation !== submitGen) return;
    if (res && res.ok === false) {
      aw.submitting = false;
      syncAuthAutoUI();
      if (!auto) toast(res.message || "提交确认失败", "err");
      return;
    }
    toast(auto ? "已自动提交授权校验，等待挂载完成..." : "已提交确认，等待挂载完成...");
  } catch (err) {
    if (aw.generation !== submitGen) return;
    aw.submitting = false;
    syncAuthAutoUI();
    if (!auto) toast(err.message, "err");
  }
}

function markAuthLinkOpened() {
  const aw = state.authWatch;
  if (!aw.key) return;
  clearAuthWatchTimers();
  aw.openedAt = Date.now();
  aw.linkClicked = true;
  aw.leftPage = false;
  aw.autoPaused = false;
  syncAuthAutoUI();
}

function handleAuthLeavePage() {
  const aw = state.authWatch;
  if (!aw.key || aw.openedAt <= 0) return;
  aw.leftPage = true;
  if (aw.countdownTimer) {
    clearAuthWatchTimers();
    syncAuthAutoUI();
  }
}

function scheduleAutoDriveSubmit() {
  const aw = state.authWatch;
  if (
    aw.kind !== "drive"
    || !aw.key
    || !aw.openedAt
    || !aw.leftPage
    || aw.submitting
    || aw.autoPaused
    || aw.autoProbeRemaining <= 0
    || aw.countdownTimer
  ) {
    return;
  }
  if (Date.now() - aw.openedAt < 1200) return;
  aw.countdownLeft = 2;
  aw.countdownTimer = setInterval(() => {
    aw.countdownLeft -= 1;
    if (aw.countdownLeft <= 0) {
      clearAuthWatchTimers();
      submitAuthConfirmation(true);
    } else {
      syncAuthAutoUI();
    }
  }, 1000);
  syncAuthAutoUI();
}

function handleExternalDriveLeave() {
  const ext = state.pendingExternalDriveRefresh;
  if (!ext || !ext.armed) return;
  ext.leftPage = true;
}

async function _runExternalDriveRefresh(ext) {
  const targetBatch = ext?.targetBatch || "";
  const prevActive = state.activeBatch;
  const startSelectSeq = state.selectSeq;
  const startWorkspace = `${state.lastDriveEmail}|${state.lastDriveTokenFp}|${state.lastDriveAuthEpoch}`;
  const prevPending = state.pendingExternalDriveRefresh;
  if (ext) {
    ext.armed = false;
    ext.leftPage = false;
    ext.targetBatch = "";
  }
  if ($("externalUploadReturnHint")) $("externalUploadReturnHint").classList.add("hidden");
  const refreshPromise = refreshBatches(false, { skipActiveDetail: true });
  const myRefreshSeq = state.refreshBatchesSeq;
  await refreshPromise;
  const curWorkspace = `${state.lastDriveEmail}|${state.lastDriveTokenFp}|${state.lastDriveAuthEpoch}`;
  if (state.refreshBatchesSeq !== myRefreshSeq || curWorkspace !== startWorkspace) {
    return;
  }
  const clearedMissingPrevActive = Boolean(prevActive && state.activeBatch === "");
  if (state.selectSeq !== startSelectSeq && !clearedMissingPrevActive) {
    return;
  }
  if (state.hasUnsavedGrouping) {
    if (ext && !ext.armed && state.pendingExternalDriveRefresh === prevPending) {
      ext.armed = true;
      ext.leftPage = false;
      ext.targetBatch = targetBatch;
      if ($("externalUploadReturnHint")) $("externalUploadReturnHint").classList.remove("hidden");
    }
    return;
  }
  if (targetBatch && state.batches.some((b) => b.name === targetBatch)) {
    await onSelectBatch(targetBatch, true, true);
  } else if (state.activeBatch && getBatchObj()) {
    await onSelectBatch(state.activeBatch, true, true);
  }
}

async function handleExternalDriveReturn() {
  const ext = state.pendingExternalDriveRefresh;
  if (!ext || !ext.armed || !ext.leftPage) return;
  const running = !!(state.activeJob && state.activeJob.status === "running");
  const driveOk = state.status?.gdrive?.installed !== false && !!state.status?.gdrive?.connected;
  if (!driveOk || running || state.savingGrouping || state.hasUnsavedGrouping || state.authWatch.key || state.status?.pending_auth) {
    return;
  }
  await _runExternalDriveRefresh(ext);
}

function handleAuthReturnToPage() {
  const aw = state.authWatch;
  if (!aw.key || !aw.openedAt) return;
  if (aw.kind === "drive") {
    scheduleAutoDriveSubmit();
  } else if (aw.kind === "rclone" && aw.leftPage) {
    aw.leftPage = false;
    refreshStatus();
  }
}

function getAuthPromptKey(pending) {
  if (!pending || !pending.url) return "";
  return pending.prompt_id || `${pending.kind || "drive"}:${pending.url}`;
}

function renderAuthBanner(pending) {
  const banner = $("authBanner");
  const modal = $("authModal");
  const wasModalVisible = Boolean(modal && !modal.classList.contains("hidden"));
  const wasFocusInBanner = Boolean(
    banner
    && !banner.classList.contains("hidden")
    && document.activeElement
    && typeof banner.contains === "function"
    && banner.contains(document.activeElement)
  );
  if (!pending || !pending.url) {
    const prevFocus = state.authWatch.previousFocus;
    resetAuthWatch();
    if (banner) banner.classList.add("hidden");
    if (modal) modal.classList.add("hidden");
    setAuthModalBackgroundInert(false);
    if (wasModalVisible || wasFocusInBanner) {
      const target = isFocusableElement(prevFocus) ? prevFocus : $("btnStartSession");
      if (isFocusableElement(target)) target.focus();
    }
    renderJobCard();
    return;
  }

  const kind = pending.kind || "drive";
  const key = getAuthPromptKey(pending);
  const isNewPrompt = key !== state.authWatch.key;
  if (isNewPrompt) {
    clearAuthWatchTimers();
    const probeRem =
      pending.auto_probe_remaining !== undefined ? Number(pending.auto_probe_remaining) : (kind === "drive" ? 3 : 0);
    state.authWatch.generation += 1;
    state.authWatch.key = key;
    state.authWatch.kind = kind;
    state.authWatch.url = pending.url;
    state.authWatch.message = pending.message || "";
    state.authWatch.autoProbeRemaining = probeRem;
    state.authWatch.minimized = false;
    // google-colab-cli opens the Drive consent page in the default browser automatically,
    // so arm leave/return tracking immediately (including if focus already moved away).
    state.authWatch.openedAt = (kind === "drive" && probeRem > 0) ? Date.now() : 0;
    state.authWatch.linkClicked = false;
    state.authWatch.leftPage = Boolean(
      kind === "drive"
      && probeRem > 0
      && (document.hidden || (typeof document.hasFocus === "function" && !document.hasFocus()))
    );
    state.authWatch.submitting = false;
    state.authWatch.autoPaused = false;
  } else if (pending.message) {
    state.authWatch.message = pending.message;
  }

  const titleText =
    kind === "rclone"
      ? "Google Drive 直连授权（浏览器点允许即自动完成）"
      : kind === "oauth"
        ? "Colab Google 账号登录授权"
        : "Colab GPU 挂载云盘授权（每次新开 GPU 仅需点一次）";
  const badgeText =
    kind === "rclone" ? "云盘直连授权" : kind === "oauth" ? "Colab 账号登录" : "需挂载 Google 云盘";
  const hintText =
    kind === "rclone"
      ? "浏览器点击“允许”后会自动回调并关闭本弹窗"
      : kind === "oauth"
        ? "复制 Google 页面显示的授权码粘贴到上方并提交"
        : "完成允许并切回本页后，程序将自动检测并继续挂载";

  $("authBannerTitle").textContent = titleText;
  $("authBannerMsg").textContent = pending.message || "";
  $("authBannerLink").href = pending.url;
  if ($("authBannerLinkQuick")) $("authBannerLinkQuick").href = pending.url;
  if ($("authModalBadge")) $("authModalBadge").textContent = badgeText;
  if ($("authModalTitle")) $("authModalTitle").textContent = titleText;
  if ($("authModalMsg")) $("authModalMsg").textContent = pending.message || "";
  if ($("authModalHint")) $("authModalHint").textContent = hintText;

  const input = $("authCodeInput");
  const submitBtn = $("btnSubmitAuth");
  const submitQuick = $("btnSubmitAuthQuick");
  if (kind === "rclone") {
    input.classList.add("hidden");
    submitBtn.classList.add("hidden");
    if (submitQuick) submitQuick.classList.add("hidden");
  } else if (kind === "oauth") {
    input.classList.remove("hidden");
    if (isNewPrompt) input.value = "";
    submitBtn.classList.remove("hidden");
    submitBtn.textContent = "2. 提交授权码";
    if (submitQuick) submitQuick.classList.add("hidden");
  } else {
    input.classList.add("hidden");
    submitBtn.classList.remove("hidden");
    submitBtn.textContent = "2. 我已在浏览器点允许，继续挂载";
    if (submitQuick) {
      submitQuick.classList.remove("hidden");
      submitQuick.textContent = "我已允许，继续挂载";
    }
  }

  if (state.authWatch.minimized) {
    if (modal) modal.classList.add("hidden");
    if (banner) banner.classList.remove("hidden");
    setAuthModalBackgroundInert(false);
    if (wasModalVisible) {
      const expandBtn = $("btnExpandAuthModal");
      if (isFocusableElement(expandBtn)) expandBtn.focus();
    }
  } else {
    const settingsModal = $("settingsModal");
    if (!wasModalVisible) {
      const active = document.activeElement;
      const inModal = Boolean(active && modal && typeof modal.contains === "function" && modal.contains(active));
      const inBanner = Boolean(active && banner && typeof banner.contains === "function" && banner.contains(active));
      const inSettings = Boolean(active && settingsModal && typeof settingsModal.contains === "function" && settingsModal.contains(active));
      if (active && active !== document.body && !inModal && !inBanner && !inSettings) {
        state.authWatch.previousFocus = active;
      }
    }
    if (settingsModal) settingsModal.classList.add("hidden");
    if (banner) banner.classList.add("hidden");
    if (modal) modal.classList.remove("hidden");
    setAuthModalBackgroundInert(true);
    if (!wasModalVisible || isNewPrompt) {
      const focusTarget = (kind === "oauth" && input && !input.classList.contains("hidden"))
        ? input
        : $("authBannerLink");
      if (isFocusableElement(focusTarget)) focusTarget.focus();
    }
  }
  syncAuthAutoUI();
  renderJobCard();
}

function formatRemainingTime(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return mins > 0 ? `${mins} 分 ${rem} 秒` : `${rem} 秒`;
}

function renderGpuGuardBanner() {
  const banner = $("gpuGuardBanner");
  if (!banner) return;
  const running = !!(state.activeJob && state.activeJob.status === "running");
  const gpuOnline = !!(state.status?.session_active);
  const hasUnmanagedOrphan = Array.isArray(state.status?.orphan_endpoints) && state.status.orphan_endpoints.length > 0;
  const keepaliveBtn = $("btnGpuKeepalive");
  if (running || (!gpuOnline && !hasUnmanagedOrphan)) {
    banner.classList.add("hidden");
    if (keepaliveBtn) keepaliveBtn.classList.remove("hidden");
    return;
  }
  const epText = hasUnmanagedOrphan
    ? state.status.orphan_endpoints
        .map((item) => (item?.hardware ? `${item.endpoint} (${item.hardware})` : item?.endpoint))
        .filter(Boolean)
        .join("、")
    : "";
  if (state.gpuIdleRemaining != null) {
    banner.classList.remove("hidden");
    $("gpuGuardTitle").textContent = hasUnmanagedOrphan
      ? "Colab GPU 空闲自动释放倒计时（含 `[?]` 未托管孤儿）"
      : "Colab GPU 空闲自动释放倒计时";
    const orphanSuffix = hasUnmanagedOrphan
      ? ` 另外当前还存在无法复用的服务端孤儿运行时 [?]（${epText}），点击释放将一并清理。`
      : "";
    $("gpuGuardMsg").textContent = `当前 GPU 已长时间无操作，将于 ${formatRemainingTime(state.gpuIdleRemaining)} 后自动释放，防止持续空转消耗额度。${orphanSuffix}`;
    if (keepaliveBtn) keepaliveBtn.classList.remove("hidden");
    $("btnGpuKeepalive").textContent = "我还再用（重置 15 分钟）";
    return;
  }
  if (hasUnmanagedOrphan) {
    banner.classList.remove("hidden");
    if (!gpuOnline) {
      $("gpuGuardTitle").textContent = "检测到 Colab 服务端未托管孤儿会话 `[?]`";
      $("gpuGuardMsg").textContent = `发现无法复用的服务端孤儿运行时：${epText}。请点击右侧立即释放，避免持续扣额或触发新建报错 412。`;
    } else {
      $("gpuGuardTitle").textContent = "检测到在线会话及未托管孤儿会话 `[?]`";
      $("gpuGuardMsg").textContent = `除当前在线会话外，还检测到无法复用的服务端孤儿运行时 [?]（${epText}）；点击右侧释放将一并停止全部会话以防额外扣额。`;
    }
    if (keepaliveBtn) keepaliveBtn.classList.add("hidden");
    return;
  }
  if (keepaliveBtn) keepaliveBtn.classList.remove("hidden");
  if (state.status?.orphan_detected) {
    banner.classList.remove("hidden");
    $("gpuGuardTitle").textContent = "检测到上次遗留的在线 Colab GPU 运行时";
    $("gpuGuardMsg").textContent = "程序启动时发现上次会话仍在线。如继续操作可点击右侧复用并重置计时；如已无需运行，建议立即释放以节省配额。";
    $("btnGpuKeepalive").textContent = "继续复用该 GPU";
    return;
  }
  banner.classList.add("hidden");
}

function notifyUserActivity(force = false) {
  const hasUnmanagedOrphan = Array.isArray(state.status?.orphan_endpoints) && state.status.orphan_endpoints.length > 0;
  const gpuOnline = !!(state.status?.session_active || state.status?.gpu_active);
  if (!gpuOnline) return;
  const hasGuard = state.gpuIdleRemaining != null || !!state.status?.orphan_detected;
  const now = Date.now();
  if (!force && !hasGuard && now - state.lastKeepaliveSentAt < 30000) return;
  state.lastKeepaliveSentAt = now;
  if (hasGuard) {
    state.gpuIdleRemaining = null;
    if (state.status && !hasUnmanagedOrphan) {
      state.status.orphan_detected = false;
    }
    renderGpuGuardBanner();
  }
  api("/api/session/keepalive", { method: "POST" }).catch(() => {});
}

async function syncAfterJobSucceeded(job, statusObj = null, showToast = false) {
  if (!job || job.status !== "succeeded" || !job.id) return;
  if (state.syncedSucceededJobs.has(job.id)) return;
  state.syncedSucceededJobs.add(job.id);
  if (showToast) {
    const partial = !!job.result?.partial_failure;
    toast(
      partial ? `部分完成：${job.title}（请查看日志）` : `完成：${job.title}`,
      partial ? "err" : "ok"
    );
  }
  let st = statusObj;
  if (!st?.gdrive?.connected) {
    st = await refreshStatus(!!st?.gdrive?.checking);
    if (st?.gdrive?.checking) {
      st = await refreshStatus(true);
    }
  }
  const isStaleUploadWorkspace = job.kind === "upload" && job.result?.last_batch_updated === false;
  if (job.kind === "upload" && !isStaleUploadWorkspace && job.result?.batch_name && state.config) {
    state.config.last_batch = job.result.batch_name;
  }
  if (st?.gdrive?.connected) {
    const nextBatch = (job.kind === "upload" && job.result?.batch_name)
      ? job.result.batch_name
      : state.activeBatch;
    if ((job.kind === "upload" && !isStaleUploadWorkspace) || job.kind === "uvr" || job.kind === "applio") {
      await refreshBatches(true);
      if (nextBatch && state.batches.some((b) => b.name === nextBatch)) {
        await onSelectBatch(nextBatch, true, true);
      }
    }
    if (job.kind === "hf_import" || job.kind === "upload_model") {
      const importedFolder = job.result?.folder_name || "";
      await loadApplioModels(true, true, importedFolder);
    }
  }
  if (st?.logged_in && !st?.checking) {
    if (job.kind === "session") {
      refreshColabQuota(true, { scheduleFollowupIfZeroRate: true });
    } else if (job.kind === "uvr" || job.kind === "applio" || job.kind === "hf_import") {
      refreshColabQuota(true);
    }
  }
}

function formatQuotaDurationShort(hours) {
  if (hours == null || !Number.isFinite(Number(hours)) || Number(hours) < 0) return "";
  const totalMin = Math.round(Number(hours) * 60);
  if (totalMin <= 0) return "0m";
  if (totalMin < 60) return `${totalMin}m`;
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

function formatQuotaDurationStandby(hours) {
  if (hours == null || !Number.isFinite(Number(hours)) || Number(hours) < 0) return "";
  const val = Number(hours);
  if (val <= 0) return "0m";
  if (val < 1) return `${Math.max(1, Math.round(val * 60))}m`;
  return `${val.toFixed(1)}h`;
}

function formatQuotaDurationLong(hours) {
  if (hours == null || !Number.isFinite(Number(hours)) || Number(hours) < 0) return "";
  const totalMin = Math.round(Number(hours) * 60);
  if (totalMin <= 0) return "0 分钟";
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  if (h <= 0) return `${totalMin} 分钟`;
  if (m <= 0) return `${h} 小时`;
  return `${h} 小时 ${m} 分钟`;
}

function formatRefillTime(tsSec) {
  const ts = Number(tsSec);
  if (!tsSec || !Number.isFinite(ts) || ts <= 0) return "";
  const d = new Date(ts * 1000);
  if (Number.isNaN(d.getTime())) return "";
  const now = new Date();
  const pad2 = (n) => String(n).padStart(2, "0");
  const hm = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  const dayStart = (dt) => new Date(dt.getFullYear(), dt.getMonth(), dt.getDate()).getTime();
  const diffDays = Math.round((dayStart(d) - dayStart(now)) / 86400000);
  if (diffDays === 0) return `今天 ${hm}`;
  if (diffDays === 1) return `明天 ${hm}`;
  if (diffDays === 2) return `后天 ${hm}`;
  return `${d.getMonth() + 1}月${d.getDate()}日 ${hm}`;
}

function buildQuotaTooltip(status, quota, mismatch) {
  const colabEmail = (status?.email || "").trim();
  const lines = [
    `Colab 账号：${colabEmail || "已登录"}${mismatch ? "（⚠️ 与云盘账号不一致）" : ""}`,
  ];
  if (!quota) {
    lines.push(state.quotaFetching ? "正在获取 Colab 可用额度..." : "点击可刷新 Colab 可用额度");
    return lines.join("\n");
  }
  if (!quota.available) {
    lines.push(quota.error ? `额度暂不可用：${quota.error}` : "暂未获取到 Colab 额度信息");
    lines.push("点击可立即重试刷新");
    return lines.join("\n");
  }

  const targetGpu = quota.target_gpu || (state.config?.gpu_type || "T4").toUpperCase();
  if (quota.tier === "paid") {
    lines.push("账号类型：付费算力 (Compute Units)");
    const bal = Number(quota.balance_cu || 0).toFixed(2);
    if (quota.free_cu != null && quota.free_cu > 0) {
      lines.push(`剩余算力：付费余额 ${bal} CU + 免费池 ${Number(quota.free_cu).toFixed(2)} CU`);
    } else {
      lines.push(`剩余算力：付费余额 ${bal} CU`);
    }
  } else if (quota.tier === "free") {
    lines.push("账号类型：免费额度");
    if (quota.free_cu != null) {
      lines.push(`剩余算力：免费池 ${Number(quota.free_cu).toFixed(2)} CU (${quota.free_tokens ?? 0} tokens)`);
    } else {
      lines.push(`剩余算力：免费额度可用（Google 暂未披露剩余 token）`);
    }
  } else if (quota.tier === "exhausted") {
    lines.push("账号类型：免费额度（当前已耗尽或目标 GPU 受限）");
    if (quota.free_cu != null) {
      lines.push(`剩余算力：${Number(quota.free_cu).toFixed(2)} CU (${quota.free_tokens ?? 0} tokens)`);
    }
  } else {
    lines.push("账号类型：额度信息受限");
  }

  if (Number(quota.consumption_rate_hourly || 0) > 0) {
    lines.push(`消耗速率：实时速率 ${Number(quota.consumption_rate_hourly).toFixed(2)} CU/hr（活跃会话 ${quota.assignments_count || 0} 个）`);
  } else if (quota.estimate_mode === "observed_rate" && quota.estimate_rate_used) {
    lines.push(`参考速率：按 ${targetGpu} 历史实测 ${Number(quota.estimate_rate_used).toFixed(2)} CU/hr 估算（待机）`);
  } else if (quota.estimate_mode === "default_rate" && quota.estimate_rate_used) {
    lines.push(`参考速率：按 ${targetGpu} 默认参考 ${Number(quota.estimate_rate_used).toFixed(2)} CU/hr 估算（待机）`);
  }

  if (quota.target_gpu_eligible === false) {
    lines.push(`目标 GPU (${targetGpu})：当前账号不可申请`);
  }
  if (quota.estimated_hours != null) {
    lines.push(
      quota.estimated_hours <= 0
        ? "预计可用时长：0 分钟（额度已耗尽）"
        : `预计可用时长：约 ${formatQuotaDurationLong(quota.estimated_hours)}`
    );
  }

  const refillStr = formatRefillTime(quota.next_refill_ts);
  if (refillStr) {
    lines.push(`下次免费额度补充：${refillStr}`);
  }
  if (Array.isArray(quota.eligible_gpus) && quota.eligible_gpus.length) {
    lines.push(`可用 GPU：${quota.eligible_gpus.join("、")}`);
  }
  if (Array.isArray(quota.ineligible_gpus) && quota.ineligible_gpus.length) {
    lines.push(`受限 GPU：${quota.ineligible_gpus.join("、")}`);
  }
  lines.push("点击可立即刷新额度");
  return lines.join("\n");
}

function clearQuotaStartupRetry() {
  if (state.quotaStartupRetryTimer) {
    clearTimeout(state.quotaStartupRetryTimer);
    state.quotaStartupRetryTimer = null;
  }
}

function stopQuotaPolling() {
  if (state.quotaPollTimer) {
    clearInterval(state.quotaPollTimer);
    state.quotaPollTimer = null;
  }
}

function clearColabQuotaState() {
  state.colabQuota = null;
  state.quotaFetching = false;
  state.quotaFetchSeq += 1;
  state.lastQuotaFetchAt = 0;
  stopQuotaPolling();
  clearQuotaStartupRetry();
}

function syncQuotaPolling() {
  const st = state.status;
  const gpuOnline = Boolean(
    st?.logged_in
    && !st?.checking
    && (st?.session_active || st?.gpu_active)
  );
  const shouldPoll = gpuOnline && !document.hidden;
  if (shouldPoll && !state.quotaPollTimer) {
    state.quotaPollTimer = setInterval(() => {
      if (!document.hidden && state.status?.logged_in && (state.status?.session_active || state.status?.gpu_active)) {
        refreshColabQuota(true);
      }
    }, 75000);
  } else if (!shouldPoll && state.quotaPollTimer) {
    stopQuotaPolling();
  }
}

function renderQuotaPills() {
  const status = state.status;
  const quota = state.colabQuota;
  const driveOk = status?.gdrive?.installed !== false && !!status?.gdrive?.connected;
  const driveEmail = (status?.gdrive?.email || "").trim();
  const colabEmail = (status?.email || "").trim();
  const mismatch = Boolean(
    status?.account_mismatch
    || (driveOk && status?.logged_in && driveEmail && colabEmail && driveEmail.toLowerCase() !== colabEmail.toLowerCase())
  );

  const colabInstalled = status?.installed !== false;
  const colabChecking = colabInstalled && !!status?.checking;
  const colabErr = colabInstalled && !colabChecking && !status?.logged_in && !!status?.error;
  const hasQuota = Boolean(status?.logged_in && quota?.available);
  const isBalanceExhausted = Boolean(
    hasQuota && (quota.tier === "exhausted" || (quota.effective_cu != null && quota.effective_cu <= 0))
  );
  const isTargetGpuIneligible = Boolean(hasQuota && quota.target_gpu_eligible === false);
  const isQuotaLow = Boolean(
    hasQuota
    && quota.estimated_hours != null
    && quota.estimated_hours >= 0
    && quota.estimated_hours < 0.5
  );
  const accountWarn = isBalanceExhausted || isTargetGpuIneligible || isQuotaLow;
  const sessionWarn = isBalanceExhausted || isQuotaLow;

  $("accountDot").className = status?.logged_in
    ? ((mismatch || accountWarn) ? "dot dot-warn" : "dot dot-ok")
    : colabChecking
      ? "dot dot-warn"
      : "dot dot-err";

  let accountTxt = !colabInstalled
    ? "未装 colab-cli"
    : status?.logged_in
      ? (colabEmail ? `Colab ${colabEmail}` : "Colab 已登录")
      : colabChecking
        ? "检测 Colab..."
        : colabErr
          ? "Colab 连接失败"
          : "Colab 未登录";

  if (status?.logged_in && !status?.session_active && quota?.available) {
    if (isBalanceExhausted || isTargetGpuIneligible) {
      accountTxt += " · GPU 额度不足";
    } else if (quota.tier === "paid") {
      accountTxt += ` · ${Number(quota.balance_cu || 0).toFixed(1)} CU`;
    } else if (quota.estimated_hours != null) {
      accountTxt += ` · 约剩 ${formatQuotaDurationStandby(quota.estimated_hours)}`;
    } else if (quota.tier === "free" && quota.target_gpu_eligible === true) {
      accountTxt += ` · 免费 ${quota.target_gpu || "T4"} 可用`;
    }
  }

  $("accountText").textContent = accountTxt;
  $("accountPill").title = status?.logged_in
    ? buildQuotaTooltip(status, quota, mismatch)
    : accountTxt;
  $("accountPill").classList.toggle("pill-warn-box", mismatch || accountWarn);
  $("accountPill").classList.toggle("pill-clickable", !!status?.logged_in && !colabChecking);

  const hw = (status?.session_hardware || "").toUpperCase();
  if (status?.session_active) {
    if (hw === "CPU") {
      $("sessionDot").className = "dot dot-warn";
      $("sessionText").textContent = "CPU 运行中（请切 GPU）";
      $("sessionPill").classList.add("pill-warn-box");
    } else {
      let sessTxt = `${hw || "GPU"} 运行中${status.drive_mounted ? " · 已挂盘" : ""}`;
      if (quota?.available) {
        if (isBalanceExhausted) {
          sessTxt += " · GPU 额度耗尽";
        } else if (quota.estimated_hours != null && quota.estimated_hours > 0) {
          const dur = formatQuotaDurationShort(quota.estimated_hours);
          sessTxt += quota.estimate_mode === "live" ? ` · 剩约 ${dur}` : ` · 约剩 ${dur}`;
        }
      }
      $("sessionDot").className = sessionWarn ? "dot dot-warn" : "dot dot-ok";
      $("sessionText").textContent = sessTxt;
      $("sessionPill").classList.toggle("pill-warn-box", sessionWarn);
    }
  } else {
    $("sessionDot").className = "dot dot-muted";
    $("sessionText").textContent = "GPU 待机（按需启动）";
    $("sessionPill").classList.remove("pill-warn-box");
  }
  $("sessionPill").classList.toggle("pill-clickable", !!status?.logged_in && !colabChecking);
  $("sessionPill").title = status?.logged_in
    ? buildQuotaTooltip(status, quota, mismatch)
    : $("sessionText").textContent;
}

async function refreshColabQuota(force = false, opts = {}) {
  const { manual = false, scheduleFollowupIfZeroRate = false } = opts;
  const st = state.status;
  if (!st?.logged_in || st?.checking || st?.installed === false) return null;

  const now = Date.now();
  if (manual && (state.quotaFetching || now - state.lastQuotaFetchAt < 1000)) {
    return state.colabQuota;
  }
  if (!force && state.quotaFetching) return state.colabQuota;

  const seq = ++state.quotaFetchSeq;
  state.quotaFetching = true;
  state.lastQuotaFetchAt = now;
  if (manual) renderQuotaPills();
  try {
    const data = await api(force ? "/api/colab/quota?force=true" : "/api/colab/quota");
    if (seq !== state.quotaFetchSeq) return state.colabQuota;
    if (!state.status?.logged_in) return null;
    state.colabQuota = data;
    renderQuotaPills();
    if (manual) {
      if (!data?.available) {
        toast(data?.error ? `刷新额度失败：${data.error}` : "暂未获取到 Colab 额度信息", "err");
      } else {
        toast("已刷新 Colab 可用额度");
      }
    }
    if (
      scheduleFollowupIfZeroRate
      && state.status?.session_active
      && (!data?.available || Number(data?.consumption_rate_hourly || 0) <= 0)
    ) {
      clearQuotaStartupRetry();
      state.quotaStartupRetryTimer = setTimeout(() => {
        state.quotaStartupRetryTimer = null;
        if (state.status?.logged_in && !state.status?.checking && state.status?.session_active && !document.hidden) {
          refreshColabQuota(true);
        }
      }, 7000);
    }
    return data;
  } catch (err) {
    if (manual && seq === state.quotaFetchSeq) {
      toast(err.message, "err");
    }
    return null;
  } finally {
    if (seq === state.quotaFetchSeq) {
      state.quotaFetching = false;
      if (manual) renderQuotaPills();
    }
  }
}

function renderStatus(status, activeJob, recentJobs = null) {
  const prevStatus = state.activeJob?.status;
  const nextStatus = activeJob?.status;
  const prevSessionActive = Boolean(state.status?.session_active);
  const prevColabEmail = (state.lastColabEmail || "").trim();
  state.status = status;
  if (activeJob) {
    if (!state.activeJob || state.activeJob.id !== activeJob.id) {
      state.jobProgress = { percent: null, detail: "" };
    }
    state.activeJob = activeJob;
  }
  if (Array.isArray(recentJobs)) {
    state.recentJobs = recentJobs;
  }
  renderJobCard();
  renderRecentJobs();

  const driveInstalled = status?.gdrive?.installed !== false;
  const driveChecking = driveInstalled && !!status?.gdrive?.checking;
  const driveOk = driveInstalled && !!status?.gdrive?.connected;
  const driveEmail = (status?.gdrive?.email || "").trim();
  const prevDriveEmail = (state.lastDriveEmail || "").trim();
  const driveTokenFp = (status?.gdrive?.token_fp || "").trim();
  const rawAuthEpoch = status?.gdrive?.auth_epoch;
  const driveAuthEpoch = rawAuthEpoch !== undefined && rawAuthEpoch !== null ? rawAuthEpoch : null;
  const prevDriveTokenFp = (state.lastDriveTokenFp || "").trim();
  const prevDriveAuthEpoch = state.lastDriveAuthEpoch;
  const emailChanged = Boolean(
    driveEmail && prevDriveEmail && prevDriveEmail.toLowerCase() !== driveEmail.toLowerCase()
  );
  const tokenFpChanged = Boolean(
    driveTokenFp && prevDriveTokenFp && prevDriveTokenFp !== driveTokenFp
  );
  const authEpochChanged = (
    prevDriveAuthEpoch !== null && driveAuthEpoch !== null && prevDriveAuthEpoch !== driveAuthEpoch
  );
  const workspaceSwitched = driveOk && (tokenFpChanged || authEpochChanged || emailChanged);
  if (driveOk) {
    if (workspaceSwitched) {
      state.lastDriveEmail = driveEmail;
      state.lastDriveTokenFp = driveTokenFp;
      state.lastDriveAuthEpoch = driveAuthEpoch;
    } else {
      if (driveEmail) state.lastDriveEmail = driveEmail;
      if (driveTokenFp) state.lastDriveTokenFp = driveTokenFp;
      if (driveAuthEpoch !== null) state.lastDriveAuthEpoch = driveAuthEpoch;
    }
  }
  const colabEmail = (status?.email || "").trim();
  const mismatch = Boolean(
    status?.account_mismatch
    || (driveOk && status?.logged_in && driveEmail && colabEmail && driveEmail.toLowerCase() !== colabEmail.toLowerCase())
  );
  $("driveDot").className = driveOk
    ? (mismatch ? "dot dot-warn" : "dot dot-ok")
    : driveChecking
      ? "dot dot-warn"
      : "dot dot-err";
  const freeSuffix = status?.gdrive?.free_gb != null ? `${Math.round(status.gdrive.free_gb)}GB 可用` : "就绪";
  $("driveText").textContent = !driveInstalled
    ? "未装 rclone"
    : driveOk
      ? (driveEmail ? `云盘 ${driveEmail} · ${freeSuffix}` : `云盘已直连 (${freeSuffix})`)
      : driveChecking
        ? "检测云盘..."
        : status?.gdrive?.error
          ? "云盘连接失败"
          : "云盘未授权";
  $("drivePill").title = driveOk
    ? `Google 云盘已直连${driveEmail ? "：" + driveEmail : ""}（${freeSuffix}）`
    : $("driveText").textContent;
  $("drivePill").classList.toggle("pill-warn-box", mismatch);

  const colabInstalled = status?.installed !== false;
  const colabChecking = colabInstalled && !!status?.checking;
  const colabEmailChanged = Boolean(
    status?.logged_in
    && colabEmail
    && prevColabEmail
    && prevColabEmail.toLowerCase() !== colabEmail.toLowerCase()
  );
  if (!status?.logged_in) {
    if (!colabChecking) state.lastColabEmail = "";
    clearColabQuotaState();
  } else {
    if (colabEmailChanged) clearColabQuotaState();
    if (colabEmail) state.lastColabEmail = colabEmail;
  }
  if (!status?.session_active) {
    state.gpuIdleRemaining = null;
  }
  renderQuotaPills();
  $("btnDriveAuth").textContent = driveInstalled ? "云盘授权" : "下载 rclone";

  const mismatchBanner = $("accountMismatchBanner");
  if (mismatchBanner) {
    mismatchBanner.classList.toggle("hidden", !mismatch);
    if (mismatch) {
      $("accountMismatchMsg").textContent = `当前 Google 云盘授权为「${driveEmail}」，但 Colab 登录为「${colabEmail}」。Colab 运行分离或翻唱时会挂载 Colab 账号的云盘，请将两者改为同一 Google 账号。`;
    }
  }

  renderAuthBanner(status?.pending_auth || null);
  renderGpuGuardBanner();

  const running = !!(state.activeJob && state.activeJob.status === "running");
  let headerTxt = "当前无任务";
  if (state.activeJob) {
    const labelMap = { running: "⏳ 进行中", succeeded: "✅ 成功", failed: "❌ 失败", cancelled: "⏹ 已取消" };
    headerTxt = `${labelMap[state.activeJob.status] || state.activeJob.status} · ${state.activeJob.title}`;
  }
  $("activeJobStatus").textContent = headerTxt;
  $("btnCancelJob").classList.toggle("hidden", !running);

  let triggeredAutoLoad = false;
  if (workspaceSwitched && (running || state.savingGrouping)) {
    state.pendingWorkspaceReload = true;
  }
  const shouldWorkspaceReload = driveOk && !running && !state.savingGrouping && (workspaceSwitched || state.pendingWorkspaceReload);
  if (shouldWorkspaceReload) {
    state.pendingWorkspaceReload = false;
    if (state.batchDetailAbort) {
      try { state.batchDetailAbort.abort(); } catch (_) {}
      state.batchDetailAbort = null;
    }
    if (state.refreshBatchesAbort) {
      try { state.refreshBatchesAbort.abort(); } catch (_) {}
      state.refreshBatchesAbort = null;
    }
    state.batchDetailTarget = "";
    state.loadingBatchDetail = false;
    state.batches = [];
    state.looseMusicFiles = [];
    state.pendingExternalDriveRefresh = { armed: false, leftPage: false, targetBatch: "" };
    if ($("externalUploadReturnHint")) $("externalUploadReturnHint").classList.add("hidden");
    state.activeBatch = "";
    state.selectSeq += 1;
    state.refreshBatchesSeq += 1;
    state.prevGroupCounts = { female: null, male: null };
    state.dryVocals = [];
    state.genderAssignments = {};
    state.hasUnsavedGrouping = false;
    state.outputs = [];
    state.applioModels = [];
    state.modelsLoadedOnce = false;
    state.autoOpenedEmptyImport = false;
    state.autoOpenedEmptyUpload = false;
    state.autoLoadedOnce = true;
    triggeredAutoLoad = true;
    if (state.config) state.config.last_batch = "";
    syncDriveFolderHints();
  }

  const driveReady = driveOk && !running && !status?.pending_auth;
  const computeReady = driveOk && !!status?.logged_in && !running && !status?.pending_auth;
  const curBatchObj = getBatchObj();
  const isKnownEmptyBatch = !!(
    curBatchObj
    && !curBatchObj.summary_only
    && (curBatchObj.music_count || 0) === 0
    && (curBatchObj.vocal_count || 0) === 0
    && (curBatchObj.deharmony_count || 0) === 0
    && (curBatchObj.dereverb_total || 0) === 0
  );
  const hasUnmanagedOrphan = Array.isArray(status?.orphan_endpoints) && status.orphan_endpoints.length > 0;
  $("btnStartSession").disabled = running || !status?.logged_in || !!status?.pending_auth;
  $("btnStopSession").disabled = running || !colabInstalled || (!status?.session_active && !hasUnmanagedOrphan);
  $("btnUploadSongs").disabled = !driveReady;
  if ($("btnOpenDriveMusic")) $("btnOpenDriveMusic").disabled = !driveReady;
  if ($("btnCreateDriveBatchUpload")) $("btnCreateDriveBatchUpload").disabled = !driveReady;
  if ($("btnArchiveLooseMusic")) $("btnArchiveLooseMusic").disabled = state.savingGrouping || !driveReady;
  if ($("btnImportDriveFolder")) $("btnImportDriveFolder").disabled = !driveReady;
  $("btnUploadModel").disabled = !driveReady;
  $("btnRunUvr").disabled = state.savingGrouping || !(computeReady && state.activeBatch && !isKnownEmptyBatch);
  $("btnSaveGrouping").disabled = state.savingGrouping || !(driveReady && state.activeBatch && state.dryVocals.length > 0);
  $("btnRunApplio").disabled = state.savingGrouping || !(computeReady && state.activeBatch);
  $("btnDownloadOutputs").disabled = !(driveReady && state.activeBatch && state.outputs.length > 0);
  syncRcloneOAuthUI();
  updateHfImportBtnState();
  updateEmptyDriveAndModelHints();
  renderLooseMusicBanner();
  renderNestedMusicNotice();

  updateGuideAndFocus();

  if (shouldWorkspaceReload) {
    renderBatches();
    renderLooseMusicBanner();
    renderNestedMusicNotice();
    renderDryVocals(true);
    renderOutputs(true);
    renderApplioModels();
    refreshBatches(true);
    loadApplioModels(true, true);
  } else if (driveOk && !state.autoLoadedOnce && !running) {
    state.autoLoadedOnce = true;
    triggeredAutoLoad = true;
    autoLoadWorkspaceData();
  } else if (!driveOk && !state.batches.length) {
    renderBatches();
  }
  if (prevStatus === "running" && nextStatus === "succeeded" && activeJob) {
    if (triggeredAutoLoad) {
      state.syncedSucceededJobs.add(activeJob.id);
    } else {
      syncAfterJobSucceeded(activeJob, status, true);
    }
  }

  syncQuotaPolling();
  if (status?.logged_in && !colabChecking) {
    const curSessionActive = Boolean(status?.session_active);
    const sessionTransitioned = prevSessionActive !== curSessionActive;
    const cfgGpu = String(state.config?.gpu_type || "").toUpperCase();
    const targetGpuMismatch = Boolean(state.colabQuota?.available && cfgGpu && state.colabQuota.target_gpu !== cfgGpu);
    if (!prevSessionActive && curSessionActive) {
      refreshColabQuota(true, { scheduleFollowupIfZeroRate: true });
    } else if (prevSessionActive && !curSessionActive) {
      refreshColabQuota(true);
    } else if (colabEmailChanged || !state.colabQuota || targetGpuMismatch || (Date.now() - state.lastQuotaFetchAt > 60000)) {
      refreshColabQuota(false);
    } else if (sessionTransitioned) {
      refreshColabQuota(true);
    }
  }
}

async function autoLoadWorkspaceData() {
  await refreshBatches(true);
  await loadApplioModels(true);
  if (state.activeBatch && getBatchObj()) {
    await onSelectBatch(state.activeBatch, true);
  }
}

async function refreshStatus(force = false) {
  try {
    const data = await api(force ? "/api/status?force=true" : "/api/status");
    renderStatus(data.status, data.active_job, data.recent_jobs);
    return data.status;
  } catch (err) {
    toast(err.message, "err");
    return null;
  }
}

function renderLooseMusicBanner() {
  const banner = $("looseMusicBanner");
  if (!banner) return;
  const driveOk = state.status?.gdrive?.installed !== false && !!state.status?.gdrive?.connected;
  const files = Array.isArray(state.looseMusicFiles) ? state.looseMusicFiles : [];
  if (!driveOk || !files.length) {
    banner.classList.add("hidden");
    return;
  }
  const musicDir = (state.config?.folders?.music_dir || "music").replace(/^\/+|\/+$/g, "") || "music";
  const preview = files.slice(0, 3).map((f) => f.name).filter(Boolean).join("、");
  const suffix = files.length > 3 ? ` 等 ${files.length} 首` : "";
  if ($("looseMusicSummary")) {
    $("looseMusicSummary").textContent = `检测到 ${musicDir}/ 根目录有 ${files.length} 首未建批次的散落原曲（${preview}${suffix}）`;
  }
  const input = $("looseArchiveBatchName");
  if (input && !input.value) {
    const d = new Date();
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    input.value = `${y}-${m}-${day}`;
  }
  banner.classList.remove("hidden");
}

function renderNestedMusicNotice() {
  const box = $("nestedMusicNotice");
  if (!box) return;
  const b = getBatchObj();
  const subdirs = Array.isArray(b?.music_subdirs) ? b.music_subdirs : [];
  const archives = Array.isArray(b?.music_archives) ? b.music_archives : [];
  const hasNested = Boolean(
    b
    && !b.summary_only
    && !state.loadingBatchDetail
    && (b.music_count || 0) === 0
    && (subdirs.length > 0 || archives.length > 0)
  );
  if (!hasNested) {
    box.classList.add("hidden");
    return;
  }
  const parts = [];
  if (subdirs.length) {
    parts.push(`子文件夹：${subdirs.slice(0, 3).join("、")}${subdirs.length > 3 ? ` 等 ${subdirs.length} 个` : ""}`);
  }
  if (archives.length) {
    parts.push(`压缩包：${archives.slice(0, 3).join("、")}${archives.length > 3 ? ` 等 ${archives.length} 个` : ""}`);
  }
  const musicDir = (state.config?.folders?.music_dir || "music").replace(/^\/+|\/+$/g, "") || "music";
  if ($("nestedMusicSummary")) {
    $("nestedMusicSummary").textContent = `批次「${b.name}」根目录暂无音频文件，但检测到${subdirs.length ? "嵌套子文件夹" : "压缩包"}`;
  }
  if ($("nestedMusicDetail")) {
    $("nestedMusicDetail").textContent = `已检测到 ${parts.join("；")}。当前流程仅扫描 ${musicDir}/${b.name}/ 根目录的音频文件，不会递归扫描或自动解压，请将音频移到批次根目录后刷新。`;
  }
  box.classList.remove("hidden");
}

function armExternalDriveRefresh(targetBatch = "") {
  const isAway = Boolean(
    document.hidden
    || (typeof document.hasFocus === "function" && !document.hasFocus())
  );
  state.pendingExternalDriveRefresh = {
    armed: true,
    leftPage: isAway,
    targetBatch: String(targetBatch || ""),
  };
  if ($("externalUploadReturnHint")) {
    if ($("externalUploadReturnMsg")) {
      $("externalUploadReturnMsg").textContent = targetBatch
        ? `已在 Google Drive 打开目录「${targetBatch}」，拖完歌曲后切回本页会自动刷新，或点击右侧手动刷新。`
        : "已在 Google Drive 打开目录，拖完歌曲后切回本页会自动刷新，或点击右侧手动刷新。";
    }
    $("externalUploadReturnHint").classList.remove("hidden");
  }
}

async function openDriveFolderInNewTab(payload, externalUploadBatch = null) {
  if (state.openingDriveFolder) return null;
  state.openingDriveFolder = true;
  const win = typeof window.open === "function" ? window.open("about:blank", "_blank") : null;
  if (win) {
    try { win.opener = null; } catch (_) {}
  }
  try {
    const res = await api("/api/drive/open-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const targetUrl = res?.url || "https://drive.google.com/drive/my-drive";
    const navigated = Boolean(win && !win.closed);
    if (navigated) {
      win.location.href = targetUrl;
      if (externalUploadBatch !== null) {
        armExternalDriveRefresh(externalUploadBatch);
      }
    } else {
      toast(`浏览器拦截或关闭了新窗口，请允许弹窗或手动访问：${targetUrl}`, "err");
    }
    return { ...(res && typeof res === "object" ? res : {}), navigated };
  } catch (err) {
    if (win && typeof win.close === "function") {
      try { win.close(); } catch (_) {}
    }
    toast(err.message, "err");
    return null;
  } finally {
    state.openingDriveFolder = false;
  }
}

async function archiveLooseMusic() {
  if (state.inFlightAction || state.savingGrouping) return;
  const rawBatch = $("looseArchiveBatchName")?.value || "";
  const cleanBatch = rawBatch.replace(/^\/+|\/+$/g, "");
  if (!cleanBatch.trim()) return toast("请填写目标批次文件夹名", "err");
  state.inFlightAction = true;
  state.savingGrouping = true;
  renderStatus(state.status, state.activeJob);
  try {
    const res = await api("/api/drive/archive-loose-music", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ batch_name: cleanBatch }),
    });
    if ($("looseArchiveBatchName")) $("looseArchiveBatchName").value = "";
    const targetBatch = res?.batch_name || cleanBatch;
    if (res?.last_batch_updated !== false) {
      if (state.config) state.config.last_batch = targetBatch;
      await refreshBatches(true);
      if (state.batches.some((b) => b.name === targetBatch)) {
        await onSelectBatch(targetBatch, true, true);
      }
    }
    toast(`已将 ${res?.moved_count || 0} 首散落歌曲云端归档到「${targetBatch}」`);
  } catch (err) {
    toast(err.message, "err");
    try { await refreshBatches(true); } catch (_) {}
  } finally {
    state.savingGrouping = false;
    state.inFlightAction = false;
    renderStatus(state.status, state.activeJob);
  }
}

async function refreshAfterExternalDriveUpload() {
  await _runExternalDriveRefresh(state.pendingExternalDriveRefresh);
}

async function importDriveFolder() {
  if (state.inFlightAction) return;
  const folderUrl = ($("importDriveFolderUrl")?.value || "").trim();
  const cleanBatch = ($("importDriveBatchName")?.value || "").replace(/^\/+|\/+$/g, "");
  if (!folderUrl) return toast("请粘贴 Google Drive 文件夹链接或 ID", "err");
  if (!cleanBatch.trim()) return toast("请输入目标批次文件夹名", "err");
  state.inFlightAction = true;
  try {
    await api("/api/drive/import-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder_url: folderUrl, batch_name: cleanBatch }),
    });
    if ($("importDriveFolderUrl")) $("importDriveFolderUrl").value = "";
    toast(`已启动云端复制到「${cleanBatch}」，请看右侧日志（0 本地流量）`);
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

function getBatchBadge(b) {
  if (b.summary_only) {
    if (b.has_output) return ["已有成品", "tag-done"];
    if (b.has_dereverb) return ["已有干音", "tag-dry"];
    return ["待分离", "tag-wait"];
  }
  if (b.output_count > 0) return ["已完成 " + b.output_count + " 首", "tag-done"];
  if (b.dereverb_female + b.dereverb_male > 0) return ["待翻唱", "tag-ready"];
  if (b.dereverb_total > 0) return ["待分男女声", "tag-dry"];
  return ["待分离", "tag-wait"];
}

function renderBatches() {
  const grid = $("batchGrid");
  if (!state.batches.length) {
    $("batchStageStrip").classList.add("hidden");
    const driveOk = !!state.status?.gdrive?.connected;
    if (!driveOk) {
      grid.innerHTML = `<div class="empty-box">未检测到 Google 云盘授权，请先点击顶部【云盘授权】完成连接。</div>`;
    } else {
      grid.innerHTML = `<div class="empty-box">Google 云盘已连接，当前还没有歌曲批次。请在下方填写新批次名直接上传歌曲（0 GPU，会自动建好云盘目录），或手动把歌传到云盘 <code>music/&lt;批次名&gt;/</code> 后点“刷新列表”。</div>`;
      if (!state.autoOpenedEmptyUpload) {
        $("uploadSongsDetails").open = true;
        state.autoOpenedEmptyUpload = true;
      }
    }
    return;
  }
  grid.innerHTML = "";
  for (const b of state.batches) {
    const [tagText, tagCls] = getBatchBadge(b);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `batch-item ${b.name === state.activeBatch ? "selected" : ""}`;
    const subLine = b.summary_only
      ? `点选加载详情 · ${b.has_music ? "有原曲" : "无原曲"} · ${b.has_dereverb ? "有干音" : "待分离"}`
      : `原曲 ${b.music_count} · 干音 ${b.dereverb_total} (${b.dereverb_female}女/${b.dereverb_male}男) · 成品 ${b.output_count}`;
    btn.innerHTML = `
      <div class="batch-top">
        <span class="batch-name" title="${escapeHtml(b.name)}">${escapeHtml(b.name)}</span>
        <span class="status-tag ${tagCls}">${tagText}</span>
      </div>
      <div class="batch-counts">${subLine}</div>
    `;
    btn.onclick = () => onSelectBatch(b.name, false);
    grid.appendChild(btn);
  }
  renderStageStrip();
}

function renderStageStrip() {
  const strip = $("batchStageStrip");
  const b = getBatchObj();
  if (!b) {
    strip.classList.add("hidden");
    return;
  }
  strip.classList.remove("hidden");
  if (b.summary_only || state.loadingBatchDetail) {
    strip.innerHTML = `<span class="stage-chip">正在读取各阶段数量...</span>`;
    return;
  }
  strip.innerHTML = `
    <span class="stage-chip ${b.music_count ? "ok" : ""}">原曲：${b.music_count}</span>
    <span class="stage-chip ${b.vocal_count ? "ok" : ""}">① 1297 人声：${b.vocal_count}</span>
    <span class="stage-chip ${b.deharmony_count ? "ok" : ""}">② 去和声主唱：${b.deharmony_count}</span>
    <span class="stage-chip ${b.dereverb_total ? "ok" : ""}">③ 去混响干音：${b.dereverb_total}</span>
  `;
}

async function onSelectBatch(name, silent = false, force = false) {
  const prevBatch = state.activeBatch;
  const nextBatch = name || "";
  if (
    !force
    && state.loadingBatchDetail
    && nextBatch
    && nextBatch === prevBatch
    && state.batchDetailTarget === nextBatch
  ) {
    if (!silent) toast(`批次「${nextBatch}」正在读取中，请稍候...`);
    return;
  }
  const seq = ++state.selectSeq;
  if (state.batchDetailAbort) {
    try { state.batchDetailAbort.abort(); } catch (_) {}
    state.batchDetailAbort = null;
  }
  state.batchDetailTarget = "";
  state.activeBatch = nextBatch;
  if (nextBatch !== prevBatch) {
    state.prevGroupCounts = { female: null, male: null };
  }
  state.dryVocals = [];
  state.genderAssignments = {};
  state.outputs = [];
  state.hasUnsavedGrouping = false;
  state.loadingBatchDetail = !!(state.status?.gdrive?.connected && state.activeBatch);

  syncDriveFolderHints();
  renderBatches();
  renderNestedMusicNotice();
  renderDryVocals();
  renderOutputs();
  if (!silent && state.activeBatch) toast(`正在读取批次「${state.activeBatch}」详情...`);
  if (state.status?.gdrive?.connected && state.activeBatch) {
    const ac = new AbortController();
    state.batchDetailAbort = ac;
    state.batchDetailTarget = nextBatch;
    try {
      const detail = await api(
        `/api/drive/batch-detail?batch_name=${encodeURIComponent(name)}${silent ? "" : "&manual=1"}`,
        { signal: ac.signal }
      );
      if (seq !== state.selectSeq) return;
      const idx = state.batches.findIndex((b) => b.name === name);
      if (idx >= 0) state.batches[idx] = detail.batch;
      state.dryVocals = detail.dry_vocals || [];
      state.genderAssignments = {};
      for (const f of state.dryVocals) state.genderAssignments[dryKey(f)] = f.group || "unassigned";
      state.outputs = detail.outputs || [];
      $("outputsPathHint").textContent = `${detail.output_dir}（共 ${state.outputs.length} 首）`;
    } catch (err) {
      if (err?.name === "AbortError" || seq !== state.selectSeq) return;
      if (!silent) toast(err.message, "err");
    } finally {
      if (state.batchDetailAbort === ac) {
        state.batchDetailAbort = null;
        state.batchDetailTarget = "";
      }
      if (seq === state.selectSeq) {
        state.loadingBatchDetail = false;
        renderBatches();
        renderNestedMusicNotice();
        renderDryVocals();
        renderOutputs();
      }
    }
    if (seq !== state.selectSeq) return;
    if (!state.applioModels.length) await loadApplioModels(true);
    updateGuideAndFocus();
  }
}

async function refreshBatches(silent = false, options = {}) {
  const skipActiveDetail = Boolean(options?.skipActiveDetail);
  const seq = ++state.refreshBatchesSeq;
  if (state.refreshBatchesAbort) {
    try { state.refreshBatchesAbort.abort(); } catch (_) {}
    state.refreshBatchesAbort = null;
  }
  const ac = new AbortController();
  state.refreshBatchesAbort = ac;
  try {
    if (!silent) toast("正在扫描云盘批次...");
    const data = await api(`/api/drive/batches${silent ? "" : "?manual=1"}`, { signal: ac.signal });
    if (seq !== state.refreshBatchesSeq) return;
    const prevActive = getBatchObj();
    const nextBatches = data.batches || [];
    state.looseMusicFiles = Array.isArray(data.loose_music_files) ? data.loose_music_files : [];
    // Preserve already-fetched detailed counts when skipping active detail reload or preserving unsaved grouping edits
    if ((silent || skipActiveDetail || state.hasUnsavedGrouping) && prevActive && !prevActive.summary_only) {
      const idx = nextBatches.findIndex((b) => b.name === prevActive.name);
      if (idx >= 0) nextBatches[idx] = prevActive;
    }
    state.batches = nextBatches;
    if (state.activeBatch && !getBatchObj()) {
      state.selectSeq += 1;
      if (state.batchDetailAbort) {
        try { state.batchDetailAbort.abort(); } catch (_) {}
        state.batchDetailAbort = null;
      }
      state.batchDetailTarget = "";
      state.loadingBatchDetail = false;
      state.activeBatch = "";
      state.prevGroupCounts = { female: null, male: null };
      state.dryVocals = [];
      state.genderAssignments = {};
      state.outputs = [];
      state.hasUnsavedGrouping = false;
      syncDriveFolderHints();
      renderNestedMusicNotice();
      renderDryVocals();
      renderOutputs();
    }
    renderBatches();
    renderLooseMusicBanner();
    updateGuideAndFocus();
    if (!silent) {
      if (!skipActiveDetail && state.activeBatch && getBatchObj() && !state.hasUnsavedGrouping) {
        await onSelectBatch(state.activeBatch, true, true);
      } else if (!skipActiveDetail && state.activeBatch && getBatchObj() && state.hasUnsavedGrouping) {
        toast("存在未保存的男/女声分组修改，已保留草稿，未重载当前批次详情", "warn");
      }
      toast(`已加载 ${state.batches.length} 个批次`);
    }
  } catch (err) {
    if (err?.name === "AbortError" || seq !== state.refreshBatchesSeq) return;
    if (!silent) toast(err.message, "err");
  } finally {
    if (state.refreshBatchesAbort === ac) {
      state.refreshBatchesAbort = null;
    }
  }
}

function syncUnsavedGroupingUI() {
  let dirty = false;
  for (const f of state.dryVocals) {
    const saved = f.group || "unassigned";
    const cur = state.genderAssignments[dryKey(f)] || "unassigned";
    if (saved !== cur) {
      dirty = true;
      break;
    }
  }
  state.hasUnsavedGrouping = dirty;
  const btn = $("btnSaveGrouping");
  if (btn && btn.textContent !== "保存中...") {
    btn.textContent = dirty ? "保存分组 *" : "保存分组";
    btn.classList.toggle("btn-dirty", dirty);
  }
}

function updateGenderCountsUI() {
  const { female, male } = countAssigned();
  $("femaleCountBadge").textContent = `${female} 首`;
  $("maleCountBadge").textContent = `${male} 首`;
  if (!state.loadingBatchDetail) {
    for (const [key, count] of [["female", female], ["male", male]]) {
      const prev = state.prevGroupCounts[key];
      const cb = $(`${key}Enabled`);
      if (prev === null) {
        cb.checked = count > 0;
      } else if (prev === 0 && count > 0) {
        cb.checked = true;
      } else if (prev > 0 && count === 0) {
        cb.checked = false;
      }
      state.prevGroupCounts[key] = count;
    }
  }
  $("femaleCard").classList.toggle("dimmed", female === 0 || !$("femaleEnabled").checked);
  $("maleCard").classList.toggle("dimmed", male === 0 || !$("maleEnabled").checked);
  syncUnsavedGroupingUI();
}

function renderDryVocals(skipStatusSync = false) {
  const list = $("dryVocalList");
  if (state.loadingBatchDetail) {
    list.innerHTML = `<div class="empty-box">正在从 Google Drive 读取干音列表...</div>`;
    updateGenderCountsUI();
    if (!skipStatusSync) renderStatus(state.status, state.activeJob);
    return;
  }
  if (!state.dryVocals.length) {
    list.innerHTML = `<div class="empty-box">${state.activeBatch ? `批次「${escapeHtml(state.activeBatch)}」还没有去混响干音，请先点第 2 步【开始三段分离】。` : "请先在第 1 步选中批次。"}</div>`;
    updateGenderCountsUI();
    if (!skipStatusSync) renderStatus(state.status, state.activeJob);
    return;
  }
  list.innerHTML = "";
  for (const item of state.dryVocals) {
    const key = dryKey(item);
    const cur = state.genderAssignments[key] || "unassigned";
    const title = extractSongTitle(item.filename);
    const row = document.createElement("div");
    row.className = "dry-item";
    row.innerHTML = `<div class="dry-name"><strong title="${escapeHtml(item.filename)}">${escapeHtml(title)}</strong><small title="${escapeHtml(item.rel_path)}">${item.size_mb} MB · ${escapeHtml(item.rel_path)}</small></div>`;

    const seg = document.createElement("div");
    seg.className = "seg-group";
    for (const opt of [
      { key: "female", label: "女声" },
      { key: "male", label: "男声" },
      { key: "unassigned", label: "跳过" },
    ]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `seg-btn ${cur === opt.key ? `active-${opt.key}` : ""}`;
      btn.textContent = opt.label;
      btn.onclick = () => {
        notifyUserActivity();
        state.genderAssignments[key] = opt.key;
        renderDryVocals();
      };
      seg.appendChild(btn);
    }
    row.appendChild(seg);
    list.appendChild(row);
  }
  updateGenderCountsUI();
  if (!skipStatusSync) renderStatus(state.status, state.activeJob);
}

async function loadDryVocals(silent = false) {
  if (!state.activeBatch) return;
  try {
    const data = await api(`/api/drive/dry-vocals?batch_name=${encodeURIComponent(state.activeBatch)}`);
    state.dryVocals = data.files || [];
    state.genderAssignments = {};
    for (const f of state.dryVocals) state.genderAssignments[dryKey(f)] = f.group || "unassigned";
    renderDryVocals();
  } catch (err) {
    if (!silent) toast(err.message, "err");
  }
}

async function saveGenderGrouping() {
  if (state.savingGrouping) return false;
  if (!state.activeBatch || !state.dryVocals.length) return false;
  state.savingGrouping = true;
  const reqBatch = state.activeBatch;
  const payloadAssignments = { ...state.genderAssignments };
  const btn = $("btnSaveGrouping");
  btn.disabled = true;
  btn.textContent = "保存中...";
  btn.classList.remove("btn-dirty");
  renderStatus(state.status, state.activeJob);
  try {
    const data = await api("/api/drive/group-gender", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ batch_name: reqBatch, assignments: payloadAssignments }),
    });
    const targetBatch = state.batches.find((b) => b.name === reqBatch);
    if (targetBatch) {
      targetBatch.summary_only = false;
      targetBatch.dereverb_female = data.counts.female;
      targetBatch.dereverb_male = data.counts.male;
      targetBatch.dereverb_unassigned = data.counts.unassigned;
      targetBatch.dereverb_total = data.counts.female + data.counts.male + data.counts.unassigned;
    }
    if (state.activeBatch === reqBatch) {
      state.dryVocals = data.files || [];
      state.genderAssignments = {};
      for (const f of state.dryVocals) state.genderAssignments[dryKey(f)] = f.group || "unassigned";
      renderDryVocals(true);
    }
    renderBatches();
    updateGuideAndFocus();
    toast(`✅ 分组已保存：女声 ${data.counts.female} 首，男声 ${data.counts.male} 首`);
    return true;
  } catch (err) {
    toast(err.message, "err");
    return false;
  } finally {
    state.savingGrouping = false;
    btn.textContent = "保存分组";
    syncUnsavedGroupingUI();
    renderStatus(state.status, state.activeJob);
  }
}

function updateModelIndexHint(group) {
  const pth = $(`${group}Model`).value;
  const found = state.applioModels.find((m) => m.pth_path === pth);
  $(`${group}IndexHint`).textContent = found
    ? `配对 Index：${found.index_path ? found.index_path.split("/").pop() : "无"} (${found.size_mb} MB)`
    : "配对 Index：未选择";
}

function updateEmptyDriveAndModelHints() {
  const driveOk = !!state.status?.gdrive?.connected;
  const noModels = driveOk && state.modelsLoadedOnce && state.applioModels.length === 0;
  const notice = $("applioEmptyNotice");
  if (notice) notice.classList.toggle("hidden", !noModels);
  if (noModels && !state.autoOpenedEmptyImport) {
    const details = $("modelImportDetails");
    if (details) details.open = true;
    state.autoOpenedEmptyImport = true;
  }
}

function getVisibleHfFiles() {
  const files = state.hfInspect?.files || [];
  if (!state.hfFolderFilter) return files;
  return files.filter((f) => f.folder === state.hfFolderFilter);
}

function formatHfRepoShort(rawUrl, emptyLabel = "未配置默认仓库") {
  const clean = String(rawUrl || "").trim();
  if (!clean) return emptyLabel;
  let stripped = clean.split(/[?#]/, 1)[0].trim().replace(/\/+$/, "");
  stripped = stripped.replace(/^https?:\/\/(?:www\.)?(?:huggingface\.co|hf-mirror\.com)\/(?:models\/)?/i, "");
  stripped = stripped.replace(/^\/+|\/+$/g, "");
  const m = stripped.match(/^([^/]+\/[^/]+)(?:\/(?:tree|blob|resolve)\/([^/]+)(?:\/(.*))?)?$/i);
  if (m) {
    const repo = m[1];
    const rev = m[2] || "";
    const sub = (m[3] || "").replace(/^\/+|\/+$/g, "");
    let label = repo;
    if (rev && !/^(?:main|master)$/i.test(rev)) {
      label += `@${rev}`;
    }
    if (sub) {
      label += `/${sub}`;
    }
    return label.length > 48 ? `${label.slice(0, 45)}...` : label;
  }
  return clean.length > 42 ? `${clean.slice(0, 39)}...` : clean;
}

function suggestFolderForHfFile(fileObj, data) {
  const folder = String(fileObj?.folder || "").trim().replace(/^\/+|\/+$/g, "");
  if (folder) {
    const seg = folder.split("/").pop() || "";
    const cleaned = seg
      .replace(/\.\.+/g, "_")
      .replace(/[\\/:*?"<>|]/g, "_")
      .replace(/^\.+|\.+$/g, "")
      .trim();
    if (cleaned && cleaned !== "." && cleaned !== "..") return cleaned;
  }
  return String(data?.suggested_folder_name || "").trim();
}

function syncDriveFolderHints() {
  const musicDir = (state.config?.folders?.music_dir || "music").replace(/^\/+|\/+$/g, "") || "music";
  const dereverbDir = (state.config?.folders?.dereverb_dir || "De-reverb").replace(/^\/+|\/+$/g, "") || "De-reverb";
  const outDir = (state.config?.folders?.output_dir || "推理后音频").replace(/^\/+|\/+$/g, "") || "推理后音频";
  const backupDir = (state.config?.folders?.applio_backup_dir || "ApplioBackup").replace(/^\/+|\/+$/g, "") || "ApplioBackup";
  const batchLabel = state.activeBatch || "<批次名>";
  const dryPath = `${dereverbDir}/${batchLabel}/`;
  if ($("btnOpenDriveMusic")) $("btnOpenDriveMusic").textContent = `打开云盘 ${musicDir}/ ↗`;
  if ($("dryListenPath")) $("dryListenPath").textContent = dryPath;
  if ($("genderCardDesc")) {
    $("genderCardDesc").innerHTML = state.activeBatch
      ? `当前批次：<code>${escapeHtml(dryPath)}</code>，点击下方女声 / 男声后点“保存分组”。`
      : `自动读取 <code>${escapeHtml(dryPath)}</code> 干音，勾选后点“保存分组”云端秒移。`;
  }
  if ($("applioCardDesc")) {
    $("applioCardDesc").innerHTML = state.activeBatch
      ? `当前批次成品输出至：<code>${escapeHtml(outDir)}/${escapeHtml(state.activeBatch)}/</code>`
      : `自动读取 <code>${escapeHtml(backupDir)}</code> 模型；成品统一汇总至 <code>${escapeHtml(outDir)}/&lt;批次名&gt;/</code>。`;
  }
  if ($("outputsPathHint")) {
    const basePath = `MyDrive/${outDir}/${state.activeBatch || "-"}`;
    $("outputsPathHint").textContent = state.outputs.length
      ? `${basePath}（共 ${state.outputs.length} 首）`
      : basePath;
  }
}

function findMatchingHfIndex(pthFile, allFiles, recommendedIndex, recommendedPth = "") {
  if (!pthFile || pthFile.ext !== ".pth") return null;
  const idxFiles = (allFiles || []).filter((f) => f.ext === ".index");
  if (!idxFiles.length) return null;
  const sameFolder = idxFiles.filter((f) => (f.folder || "") === (pthFile.folder || ""));
  const pool = sameFolder.length ? sameFolder : (pthFile.folder ? [] : idxFiles);
  if (!pool.length) return null;
  if (recommendedIndex && recommendedPth && pthFile.path === recommendedPth) {
    const rec = pool.find((f) => f.path === recommendedIndex);
    if (rec) return rec;
  }
  const pthBase = (pthFile.name || pthFile.path).replace(/\.pth$/i, "").toLowerCase();
  const pthClean = pthBase
    .replace(/(?:^|[_-])\d+e(?:_\d+s)?(?=[_.-]|$)/gi, "")
    .replace(/^[_\s-]+|[_\s-]+$/g, "");
  const idxStem = (f) => (f.name || f.path).replace(/\.index$/i, "").toLowerCase();
  const matchExactOrContains = (stem) => {
    if (!stem) return null;
    const exactHit = pool.find((f) => idxStem(f) === stem);
    if (exactHit) return exactHit;
    const escaped = stem.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const boundaryRe = new RegExp(`(?:^|[^a-z0-9])${escaped}(?:[^a-z0-9]|$)`, "i");
    const containsHits = pool
      .filter((f) => idxStem(f).includes(stem))
      .sort((a, b) => {
        const aBound = boundaryRe.test(idxStem(a)) ? 0 : 1;
        const bBound = boundaryRe.test(idxStem(b)) ? 0 : 1;
        if (aBound !== bBound) return aBound - bBound;
        return idxStem(a).length - idxStem(b).length;
      });
    return containsHits[0] || null;
  };
  const matchReverse = (stem) => {
    if (!stem) return null;
    const reverseHits = pool
      .filter((f) => {
        const s = idxStem(f);
        return s.length >= 3 && stem.includes(s);
      })
      .sort((a, b) => idxStem(b).length - idxStem(a).length);
    return reverseHits[0] || null;
  };
  const stems = pthClean && pthClean !== pthBase ? [pthBase, pthClean] : [pthBase];
  const stemHit =
    stems.reduce((hit, s) => hit || matchExactOrContains(s), null)
    || stems.reduce((hit, s) => hit || matchReverse(s), null);
  if (stemHit) return stemHit;
  if (recommendedIndex && !recommendedPth) {
    const rec = pool.find((f) => f.path === recommendedIndex);
    if (rec) return rec;
  }
  return pool[0];
}

function getConfiguredHfRepo() {
  return (state.config?.hf_model_repo || "").trim();
}

function getSavedHfRepos() {
  const cfg = state.config;
  if (!cfg) return [];
  if (Array.isArray(cfg.hf_model_repos)) {
    return cfg.hf_model_repos
      .filter((it) => it && typeof it.url === "string" && it.url.trim())
      .map((it) => ({
        name: typeof it.name === "string" ? it.name.trim() : "",
        url: it.url.trim(),
      }));
  }
  const legacy = (cfg.hf_model_repo || "").trim();
  return legacy ? [{ name: "", url: legacy }] : [];
}

function getSelectedHfQuickRepo() {
  const saved = getSavedHfRepos();
  if (state.selectedHfQuickRepo) {
    const normSel = normalizeHfRepoIdentity(state.selectedHfQuickRepo);
    const matched = saved.find(
      (it) => it.url === state.selectedHfQuickRepo || (normSel && normalizeHfRepoIdentity(it.url) === normSel)
    );
    if (matched) return matched.url;
    if (!Array.isArray(state.config?.hf_model_repos) && getConfiguredHfRepo()) {
      return getConfiguredHfRepo();
    }
  }
  return getConfiguredHfRepo() || (saved[0]?.url || "");
}

function safeDecodeUriComponent(val) {
  const s = String(val || "");
  try {
    return decodeURIComponent(s);
  } catch (_) {
    return s;
  }
}

function normalizeHfRepoIdentity(rawUrl) {
  let s = String(rawUrl || "").trim().split(/[?#]/, 1)[0].trim().replace(/\/+$/, "");
  if (!s) return "";
  s = s.replace(/^https?:\/\/(?:www\.)?(?:huggingface\.co|hf-mirror\.com)\/(?:models\/)?/i, "");
  s = s.replace(/^\/+|\/+$/g, "");
  const m = s.match(
    /^([A-Za-z0-9._-]+\/[A-Za-z0-9._-]+)(?:\/(tree|blob|resolve)\/([^/]+)(?:\/(.*))?)?$/i
  );
  if (!m) return s.toLowerCase();
  const repoId = m[1].toLowerCase();
  const kind = (m[2] || "").toLowerCase();
  if (!kind) return repoId;
  const revision = safeDecodeUriComponent(m[3] || "");
  const subpath = safeDecodeUriComponent(String(m[4] || "").replace(/^\/+|\/+$/g, "")).replace(/^\/+|\/+$/g, "");
  if (kind === "tree" && !subpath && (revision === "main" || revision === "master")) {
    return repoId;
  }
  return subpath ? `${repoId}/${kind}/${revision}/${subpath}` : `${repoId}/${kind}/${revision}`;
}

function isValidHfRepoUrlFormat(rawUrl) {
  let cleaned = String(rawUrl || "").trim().split(/[?#]/, 1)[0].trim().replace(/\/+$/, "");
  if (!cleaned) return false;
  cleaned = cleaned.replace(
    /^(https?:\/\/(?:www\.)?(?:huggingface\.co|hf-mirror\.com))\/models\//i,
    "$1/"
  );
  const m = cleaned.match(
    /^(?:https?:\/\/(?:www\.)?(?:huggingface\.co|hf-mirror\.com)\/)?([A-Za-z0-9._-]+\/[A-Za-z0-9._-]+)(?:\/(tree|blob|resolve)\/([^/]+)(?:\/(.*))?)?$/
  );
  if (!m) return false;
  const owner = m[1].split("/", 1)[0];
  return !["datasets", "spaces", "docs", "models"].includes(owner);
}

function formatHfRepoOptionLabel(item) {
  if (!item || !item.url) return "— 未配置仓库 —";
  const shortUrl = formatHfRepoShort(item.url);
  const name = (item.name || "").trim();
  return name ? `${name} · ${shortUrl}` : shortUrl;
}

function hfInspectMatchesUrl(targetUrl) {
  const target = String(targetUrl || "").trim();
  if (!target || !state.hfInspect) return false;
  const inUrl = (state.hfInspect.input_url || "").trim();
  const canonUrl = (state.hfInspect.canonical_url || "").trim();
  if (inUrl && inUrl === target) return true;
  const normTarget = normalizeHfRepoIdentity(target);
  if (!normTarget) return false;
  const normIn = normalizeHfRepoIdentity(inUrl);
  const normCanon = normalizeHfRepoIdentity(canonUrl);
  const normRepoId = normalizeHfRepoIdentity(state.hfInspect.repo_id || "");
  const inHasExplicitRefOrSubpath = /\/(?:tree|blob|resolve)\//i.test(normIn);
  const canonHasExplicitRefOrSubpath = /\/(?:tree|blob|resolve)\//i.test(normCanon);
  if (normIn && normTarget === normIn) {
    return inHasExplicitRefOrSubpath || !canonHasExplicitRefOrSubpath || normTarget === normCanon;
  }
  if (inHasExplicitRefOrSubpath || canonHasExplicitRefOrSubpath) return false;
  return (
    (!!normCanon && normTarget === normCanon)
    || (!!normRepoId && normTarget === normRepoId)
  );
}

function hfInspectMatchesDefaultRepo() {
  return hfInspectMatchesUrl(getConfiguredHfRepo());
}

function hfInspectMatchesQuickRepo() {
  return hfInspectMatchesUrl(getSelectedHfQuickRepo());
}

function syncHfSaveRepoHint() {
  const badge = $("hfRepoSavedBadge");
  if (!badge) return;
  const curUrl = (state.hfInspect?.input_url || state.hfInspect?.canonical_url || "").trim();
  if (!curUrl) {
    badge.classList.add("hidden");
    return;
  }
  const normCur = normalizeHfRepoIdentity(curUrl);
  const exists = getSavedHfRepos().some(
    (it) => it.url === curUrl || (normCur && normalizeHfRepoIdentity(it.url) === normCur)
  );
  badge.classList.toggle("hidden", !exists);
}

function renderHfQuickRepoSelect() {
  const sel = $("hfQuickRepoSelect");
  if (!sel) return;
  const saved = getSavedHfRepos();
  if (!saved.length) {
    populateSelect(sel, [{ value: "", label: "暂无已保存仓库（请点右上角【管理仓库】添加）" }], "");
    sel.disabled = true;
    return;
  }
  const selectedUrl = getSelectedHfQuickRepo();
  const opts = saved.map((it) => ({
    value: it.url,
    label: formatHfRepoOptionLabel(it),
  }));
  populateSelect(sel, opts, selectedUrl);
  sel.disabled = false;
}

function resetHfInspectBtnUI() {
  const btn = $("btnInspectHf");
  const quickRefreshBtn = $("btnHfQuickRefresh");
  if (btn) {
    btn.disabled = false;
    btn.textContent = (btn.dataset && btn.dataset.idleText) || "解析仓库模型";
  }
  if (quickRefreshBtn) quickRefreshBtn.disabled = false;
}

function invalidateHfInspect() {
  state.hfInspectSeq += 1;
  state.hfInspectLoading = false;
  state.hfInspectTargetUrl = "";
  state.hfInspectSource = "";
  state.hfInspect = null;
  state.hfSelectedFiles.clear();
  if ($("hfInspectBox")) $("hfInspectBox").classList.add("hidden");
  syncHfSaveRepoHint();
  resetHfInspectBtnUI();
}

function syncHfQuickRepoLabel() {
  const badge = $("hfQuickRepoLabel");
  if (!badge) return;
  const repoUrl = getSelectedHfQuickRepo();
  const normRepo = normalizeHfRepoIdentity(repoUrl);
  const matched = getSavedHfRepos().find(
    (it) => it.url === repoUrl || (normRepo && normalizeHfRepoIdentity(it.url) === normRepo)
  );
  badge.textContent = matched ? formatHfRepoOptionLabel(matched) : formatHfRepoShort(repoUrl);
  badge.title = repoUrl || "请点击右上角【管理仓库】添加 Hugging Face 模型仓库";
}

function syncHfQuickUI() {
  const chk = $("chkHfQuickDownload");
  const body = $("hfQuickBody");
  const sel = $("hfQuickModelSelect");
  const statusEl = $("hfQuickStatus");
  renderHfQuickRepoSelect();
  syncHfQuickRepoLabel();
  if (body && chk) body.classList.toggle("hidden", !chk.checked);
  if (!sel || !statusEl) return;

  const repoUrl = getSelectedHfQuickRepo();
  if (state.hfInspectLoading) {
    const loadingTarget = state.hfInspectTargetUrl || repoUrl || $("hfRepoUrl")?.value || "";
    populateSelect(sel, [{ value: "", label: "正在读取 Hugging Face 仓库模型..." }], "");
    sel.disabled = true;
    statusEl.textContent = `正在解析仓库 ${formatHfRepoShort(loadingTarget)} ...`;
    return;
  }

  const data = hfInspectMatchesQuickRepo() ? state.hfInspect : null;
  if (!data) {
    sel.disabled = true;
    if (!repoUrl) {
      populateSelect(sel, [{ value: "", label: "请先在 ⚙ 设置添加 Hugging Face 模型仓库" }], "");
      statusEl.textContent = "尚未保存模型仓库，点右上角【管理仓库】添加或在下方展开手动粘贴。";
    } else {
      populateSelect(sel, [{ value: "", label: "点【刷新仓库】加载模型列表" }], "");
      statusEl.textContent = `当前仓库：${formatHfRepoShort(repoUrl)}（点击【刷新仓库】解析模型列表）`;
    }
    return;
  }

  const allFiles = data.files || [];
  const mainFiles = allFiles.filter((f) => f.ext === ".pth" || f.ext === ".zip");
  const options = mainFiles.length
    ? [{ value: "", label: "— 请选择要下载的仓库模型 —" }]
    : [{ value: "", label: "仓库内未找到 .pth / .zip 模型文件" }];
  for (const f of mainFiles) {
    const tags = [];
    if (f.path === data.recommended_pth) tags.push("★ 推荐");
    if (f.is_training_weight) tags.push("训练权重");
    const suffix = tags.length ? ` [${tags.join(" · ")}]` : "";
    options.push({ value: f.path, label: `${f.path} (${f.size_mb} MB)${suffix}` });
  }

  const checkedMains = mainFiles.filter((f) => state.hfSelectedFiles.has(f.path));
  let curVal = "";
  if (checkedMains.length === 1) {
    curVal = checkedMains[0].path;
  } else if (checkedMains.length > 1) {
    options.push({ value: "__custom__", label: `— 已自定义多选 ${checkedMains.length} 个模型 —` });
    curVal = "__custom__";
  }
  populateSelect(sel, options, curVal);
  sel.disabled = mainFiles.length === 0;

  const checkedIdxs = allFiles.filter((f) => f.ext === ".index" && state.hfSelectedFiles.has(f.path));
  const targetFolder = ($("hfTargetFolder")?.value || data.suggested_folder_name || "").trim();
  if (checkedMains.length === 1) {
    const picked = checkedMains[0];
    const idxInfo = picked.ext === ".zip"
      ? "ZIP 压缩包（下载后自动解压）"
      : checkedIdxs.length
        ? `已自动配对索引：${checkedIdxs.map((f) => f.name || f.path.split("/").pop()).join(", ")}`
        : "未发现同目录 .index（仅下载 .pth）";
    statusEl.textContent = `${idxInfo} · 目标目录：ApplioBackup/${targetFolder || "-"}/`;
  } else if (checkedMains.length > 1) {
    statusEl.textContent = `已自定义选中 ${state.hfSelectedFiles.size} 个文件 · 目标目录：ApplioBackup/${targetFolder || "-"}/`;
  } else {
    statusEl.textContent = `共解析到 ${mainFiles.length} 个可选模型，请选择后再点击【下载所选模型到云盘】。`;
  }
}

function updateHfImportBtnState() {
  const btn = $("btnImportHf");
  const hint = $("hfColabLoginHint");
  const quickBtn = $("btnHfQuickImport");
  const quickHint = $("hfQuickLoginHint");
  const running = !!(state.activeJob && state.activeJob.status === "running");
  const loggedIn = !!state.status?.logged_in;
  const count = state.hfSelectedFiles.size;
  const blocked = running || !loggedIn || !!state.status?.pending_auth || count === 0;
  if (hint) hint.classList.toggle("hidden", loggedIn);
  if (quickHint) quickHint.classList.toggle("hidden", loggedIn);
  if (btn) {
    btn.textContent = count > 0 ? `Colab 直拉到云盘 (${count})` : "Colab 直拉到云盘";
    btn.disabled = blocked;
  }
  if (quickBtn) {
    const quickReady = hfInspectMatchesQuickRepo();
    quickBtn.textContent = (quickReady && count > 0) ? `下载所选模型到云盘 (${count})` : "下载所选模型到云盘";
    quickBtn.disabled = blocked || state.hfInspectLoading || !quickReady;
  }
}

function syncHfDropdownsFromSelection() {
  const data = state.hfInspect;
  if (!data) return;
  const visible = getVisibleHfFiles();
  const visibleSet = new Set(visible.map((f) => f.path));

  const pthOptions = [{ value: "", label: "— 不选 .pth / .zip —" }];
  const pthFiles = visible.filter((f) => f.ext === ".pth" || f.ext === ".zip");
  for (const f of pthFiles) {
    const tags = [];
    if (f.path === data.recommended_pth) tags.push("★ 推荐");
    if (f.is_training_weight) tags.push("训练权重");
    const suffix = tags.length ? ` [${tags.join(" · ")}]` : "";
    pthOptions.push({
      value: f.path,
      label: `${f.path} (${f.size_mb} MB)${suffix}`,
    });
  }
  const checkedPths = (data.files || []).filter(
    (f) => (f.ext === ".pth" || f.ext === ".zip") && state.hfSelectedFiles.has(f.path)
  );
  let pthVal = "";
  if (checkedPths.length === 1 && visibleSet.has(checkedPths[0].path)) {
    pthVal = checkedPths[0].path;
  } else if (checkedPths.length > 0) {
    pthOptions.push({ value: "__custom__", label: `— 已自定义勾选 ${checkedPths.length} 个权重 —` });
    pthVal = "__custom__";
  }
  populateSelect($("hfPthSelect"), pthOptions, pthVal);

  const idxOptions = [{ value: "", label: "— 不下载 .index —" }];
  const idxFiles = visible.filter((f) => f.ext === ".index");
  for (const f of idxFiles) {
    const rec = f.path === data.recommended_index ? " [★ 推荐]" : "";
    idxOptions.push({
      value: f.path,
      label: `${f.path} (${f.size_mb} MB)${rec}`,
    });
  }
  const checkedIdxs = (data.files || []).filter(
    (f) => f.ext === ".index" && state.hfSelectedFiles.has(f.path)
  );
  let idxVal = "";
  if (checkedIdxs.length === 1 && visibleSet.has(checkedIdxs[0].path)) {
    idxVal = checkedIdxs[0].path;
  } else if (checkedIdxs.length > 0) {
    idxOptions.push({ value: "__custom__", label: `— 已自定义勾选 ${checkedIdxs.length} 个索引 —` });
    idxVal = "__custom__";
  }
  populateSelect($("hfIndexSelect"), idxOptions, idxVal);
  syncHfQuickUI();
}

function renderHfFileList() {
  const data = state.hfInspect;
  const list = $("hfFileList");
  if (!data || !list) return;
  const visible = getVisibleHfFiles();
  list.innerHTML = "";
  if (!visible.length) {
    list.innerHTML = `<div class="muted" style="padding:10px;">当前筛选目录下没有模型文件。</div>`;
  } else {
    for (const f of visible) {
      const row = document.createElement("label");
      row.className = "hf-file-row";
      const left = document.createElement("div");
      left.className = "hf-file-left";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.hfSelectedFiles.has(f.path);
      cb.onchange = () => {
        if (cb.checked) state.hfSelectedFiles.add(f.path);
        else state.hfSelectedFiles.delete(f.path);
        syncHfDropdownsFromSelection();
        updateHfImportBtnState();
      };
      const nameEl = document.createElement("span");
      nameEl.className = "hf-file-name";
      nameEl.title = f.path;
      nameEl.textContent = f.path;
      left.appendChild(cb);
      left.appendChild(nameEl);

      const badges = document.createElement("div");
      badges.className = "hf-file-badges";
      if (f.path === data.recommended_pth || f.path === data.recommended_index) {
        const b = document.createElement("span");
        b.className = "hf-tag hf-tag-rec";
        b.textContent = "推荐";
        badges.appendChild(b);
      }
      if (f.is_training_weight) {
        const b = document.createElement("span");
        b.className = "hf-tag hf-tag-warn";
        b.textContent = "训练权重";
        badges.appendChild(b);
      }
      const sizeEl = document.createElement("span");
      sizeEl.className = "output-size";
      sizeEl.textContent = `${f.size_mb} MB`;
      badges.appendChild(sizeEl);

      row.appendChild(left);
      row.appendChild(badges);
      list.appendChild(row);
    }
  }
  syncHfDropdownsFromSelection();
  updateHfImportBtnState();
}

function applyHfInspectData(data, toastMsg = "") {
  state.hfInspect = data;
  state.hfFolderFilter = "";
  state.hfSelectedFiles = new Set(data.recommended_files || []);
  if ($("hfInspectBox")) $("hfInspectBox").classList.remove("hidden");
  const recMain = (data.files || []).find((f) => f.path === data.recommended_pth);
  if ($("hfTargetFolder")) {
    $("hfTargetFolder").value = recMain ? suggestFolderForHfFile(recMain, data) : (data.suggested_folder_name || "");
  }

  const pthCnt = (data.files || []).filter((f) => f.ext === ".pth" && !f.is_training_weight).length;
  const idxCnt = (data.files || []).filter((f) => f.ext === ".index").length;
  const zipCnt = (data.files || []).filter((f) => f.ext === ".zip").length;
  const parts = [`仓库：${data.repo_id} (${data.revision})`];
  if (data.suggested_repo_name) parts.push(`识别备注：${data.suggested_repo_name}`);
  if (pthCnt) parts.push(`${pthCnt} 个 .pth`);
  if (idxCnt) parts.push(`${idxCnt} 个 .index`);
  if (zipCnt) parts.push(`${zipCnt} 个 .zip`);
  if ($("hfInspectSummary")) {
    $("hfInspectSummary").textContent = parts.join(" · ");
    $("hfInspectSummary").title = data.repo_description || "";
  }

  const folderWrap = $("hfFolderFilterWrap");
  const folderSel = $("hfFolderFilter");
  if (folderWrap && folderSel) {
    if (data.folders && data.folders.length > 0) {
      folderWrap.classList.remove("hidden");
      populateSelect(
        folderSel,
        [{ value: "", label: `全部目录 (${data.files.length} 个文件)` }].concat(
          data.folders.map((dir) => ({ value: dir, label: dir }))
        ),
        ""
      );
    } else {
      folderWrap.classList.add("hidden");
    }
  }

  state.hfInspectLoading = false;
  syncHfSaveRepoHint();
  renderHfFileList();
  if (toastMsg) toast(toastMsg);
}

async function inspectHfRepo(explicitRepoUrl = "", source = "", force = false, useCache = false) {
  const override = typeof explicitRepoUrl === "string" ? explicitRepoUrl.trim() : "";
  const inspectSource = source || (override ? "quick" : "advanced");
  const repoUrl = override || ($("hfRepoUrl")?.value || getSelectedHfQuickRepo()).trim();
  if (!repoUrl) {
    syncHfQuickUI();
    return toast("请先在 ⚙ 设置添加 Hugging Face 模型仓库，或展开下方粘贴链接", "err");
  }
  if ($("hfRepoUrl")) {
    const curAdvanced = $("hfRepoUrl").value.trim();
    if (inspectSource === "advanced" || !curAdvanced || curAdvanced === (state.lastConfigHfRepo || "")) {
      $("hfRepoUrl").value = repoUrl;
    }
  }
  const cacheKey = normalizeHfRepoIdentity(repoUrl);
  if (useCache && !force && cacheKey && state.hfInspectCache.has(cacheKey)) {
    state.hfInspectSeq += 1;
    state.hfInspectLoading = false;
    state.hfInspectTargetUrl = "";
    state.hfInspectSource = "";
    resetHfInspectBtnUI();
    applyHfInspectData(state.hfInspectCache.get(cacheKey));
    return state.hfInspect;
  }

  const btn = $("btnInspectHf");
  const quickRefreshBtn = $("btnHfQuickRefresh");
  if (btn && btn.dataset && !btn.dataset.idleText) {
    btn.dataset.idleText = btn.textContent || "解析仓库模型";
  }
  const reqSeq = ++state.hfInspectSeq;
  state.hfInspectLoading = true;
  state.hfInspectTargetUrl = repoUrl;
  state.hfInspectSource = inspectSource;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "解析中...";
  }
  if (quickRefreshBtn) quickRefreshBtn.disabled = true;
  syncHfQuickUI();
  updateHfImportBtnState();
  try {
    const data = await api("/api/hf/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo_url: repoUrl }),
    });
    if (reqSeq !== state.hfInspectSeq) return;
    if (data?.auto_filled_repo_name && Array.isArray(data?.hf_model_repos) && state.config) {
      state.config.hf_model_repos = data.hf_model_repos;
      const settingsModalEl = $("settingsModal");
      const isModalClosed = !settingsModalEl || settingsModalEl.classList.contains("hidden");
      if (isModalClosed) {
        initSettingsHfReposDraft();
      } else {
        syncBlankDraftRepoName(repoUrl, data.suggested_repo_name);
      }
      renderHfQuickRepoSelect();
      syncHfQuickRepoLabel();
    }
    if (cacheKey) state.hfInspectCache.set(cacheKey, data);
    const inNorm = normalizeHfRepoIdentity(data?.input_url || "");
    if (inNorm && inNorm !== cacheKey) state.hfInspectCache.set(inNorm, data);
    const autoNameSuffix = data?.auto_filled_repo_name && data?.suggested_repo_name
      ? `；已自动识别备注名：${data.suggested_repo_name}`
      : "";
    applyHfInspectData(
      data,
      `解析完成，已为你预选推荐模型（共 ${(data.recommended_files || []).length} 个文件${autoNameSuffix}）`
    );
    return data;
  } catch (err) {
    if (reqSeq !== state.hfInspectSeq) return;
    state.hfInspectLoading = false;
    syncHfQuickUI();
    updateHfImportBtnState();
    toast(err.message, "err");
  } finally {
    if (reqSeq === state.hfInspectSeq) {
      state.hfInspectLoading = false;
      state.hfInspectTargetUrl = "";
      state.hfInspectSource = "";
      resetHfInspectBtnUI();
      syncHfQuickUI();
      updateHfImportBtnState();
    }
  }
}

async function importHfModels(requireQuickRepo = false) {
  if (state.inFlightAction) return;
  if (requireQuickRepo === true && !hfInspectMatchesQuickRepo()) {
    return toast("请先点击【刷新仓库】加载当前选中的 Hugging Face 仓库模型", "err");
  }
  if (!state.hfInspect) return toast("请先点击【解析仓库模型】", "err");
  if (!state.status?.logged_in) return toast("请先点击顶部或设置中的【登录 Colab 账号】", "err");
  const folderName = $("hfTargetFolder").value.trim();
  if (!folderName) return toast("请填写云盘目标文件夹名", "err");
  const files = Array.from(state.hfSelectedFiles);
  if (!files.length) return toast("请至少选择一个要下载的 .pth / .index / .zip 文件", "err");

  const inspectSnapshot = state.hfInspect;
  const usedUrl = (inspectSnapshot.input_url || inspectSnapshot.canonical_url || "").trim();
  const saveToRepos = requireQuickRepo === true ? false : Boolean($("chkHfSaveRepo")?.checked);
  state.inFlightAction = true;
  resetProgressCtx("hf_import", 1, 1);
  try {
    const res = await api("/api/applio/import-hf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repo_url: usedUrl,
        folder_name: folderName,
        files,
        revision: inspectSnapshot.revision || "main",
        extract_zips: $("chkHfExtractZip").checked,
        overwrite: $("chkHfOverwrite").checked,
        auto_stop: false,
        save_to_repos: saveToRepos,
        repo_name: saveToRepos ? String(inspectSnapshot.suggested_repo_name || "").trim() : "",
      }),
    });
    const usedNorm = normalizeHfRepoIdentity(usedUrl);
    if (usedNorm && inspectSnapshot) {
      state.hfInspectCache.set(usedNorm, inspectSnapshot);
    }
    if (state.config) {
      if (typeof res?.hf_model_repo === "string") {
        state.config.hf_model_repo = res.hf_model_repo;
        state.lastConfigHfRepo = res.hf_model_repo.trim();
      }
      if (Array.isArray(res?.hf_model_repos)) {
        state.config.hf_model_repos = res.hf_model_repos;
        if (!state.selectedHfQuickRepo && state.config.hf_model_repo) {
          state.selectedHfQuickRepo = state.config.hf_model_repo;
        }
        const settingsModalEl = $("settingsModal");
        const isModalClosed = !settingsModalEl || settingsModalEl.classList.contains("hidden");
        if (isModalClosed) {
          initSettingsHfReposDraft();
        } else if (res?.repo_saved || res?.repo_name_updated) {
          const savedItem = res.hf_model_repos.find(
            (it) => it?.url === usedUrl || (usedNorm && normalizeHfRepoIdentity(it?.url) === usedNorm)
          ) || { name: "", url: usedUrl };
          const existingDraftIdx = state.settingsHfReposDraft.findIndex(
            (it) => it.url === usedUrl || (usedNorm && normalizeHfRepoIdentity(it.url) === usedNorm)
          );
          if (existingDraftIdx === -1 && res?.repo_saved) {
            state.settingsHfReposDraft.push({
              name: savedItem.name || "",
              url: savedItem.url || usedUrl,
            });
            if (!state.settingsHfDefaultUrl) {
              state.settingsHfDefaultUrl = state.config.hf_model_repo || savedItem.url || usedUrl;
            }
            renderSettingsHfReposListPreservingEdit();
          } else if (existingDraftIdx !== -1 && res?.repo_name_updated && (savedItem.name || "").trim()) {
            syncBlankDraftRepoName(usedUrl, savedItem.name);
          }
        }
      }
    }
    if ($("hfRepoUrl")) $("hfRepoUrl").value = usedUrl;
    renderHfQuickRepoSelect();
    syncHfQuickRepoLabel();
    syncHfQuickUI();
    syncHfSaveRepoHint();
    updateHfImportBtnState();
    const savedSuffix = res?.repo_saved ? "（新仓库已保存到列表）" : "";
    toast(`已启动 Colab 从 Hugging Face 拉取 ${files.length} 个文件到 ApplioBackup/${folderName}/${savedSuffix}`);
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

async function uploadModelFiles() {
  if (state.inFlightAction) return;
  const files = $("uploadModelFilesInput").files;
  if (!files || !files.length) return toast("请先选择要上传的 .pth / .index / .zip 文件", "err");
  const folderName = $("uploadModelName").value.trim();
  const form = new FormData();
  form.append("folder_name", folderName);
  for (const f of files) form.append("files", f);
  state.inFlightAction = true;
  try {
    const res = await api("/api/drive/upload-model", { method: "POST", body: form });
    $("uploadModelFilesInput").value = "";
    toast(`开始直传模型到 ApplioBackup/${res.folder_name}/`);
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

function renderApplioModels(preferFolder = "") {
  const items = [{ value: "", label: "— 选择 AI 翻唱模型 —" }].concat(
    state.applioModels.map((m) => ({ value: m.pth_path, label: `${m.label} (${m.size_mb}MB)` }))
  );
  const validPaths = new Set(state.applioModels.map((m) => m.pth_path));
  let pf = $("femaleModel").value || state.config?.last_female_model || "";
  let pm = $("maleModel").value || state.config?.last_male_model || "";
  if (preferFolder) {
    const preferred = state.applioModels.find((m) => m.folder === preferFolder);
    if (preferred) {
      if (!validPaths.has(pf)) pf = preferred.pth_path;
      if (!validPaths.has(pm)) pm = preferred.pth_path;
    }
  }
  populateSelect($("femaleModel"), items, validPaths.has(pf) ? pf : "");
  populateSelect($("maleModel"), items, validPaths.has(pm) ? pm : "");
  updateModelIndexHint("female");
  updateModelIndexHint("male");
}

async function loadApplioModels(silent = false, force = false, preferFolder = "") {
  try {
    const data = await api(`/api/applio/models${force ? "?force=true" : ""}`);
    state.applioModels = data.models || [];
    state.modelsLoadedOnce = true;
    renderApplioModels(preferFolder);
    updateEmptyDriveAndModelHints();
    updateGuideAndFocus();
    if (!silent) toast(`已识别 ${state.applioModels.length} 个 AI 翻唱模型`);
  } catch (err) {
    if (!silent) toast(err.message, "err");
  }
}

async function uploadSongs() {
  if (state.inFlightAction) return;
  const batchName = $("uploadBatchName").value.replace(/^\/+|\/+$/g, "");
  const files = $("uploadFilesInput").files;
  if (!batchName.trim()) return toast("请输入新建或已有批次名", "err");
  if (!files || !files.length) return toast("请选择歌曲文件", "err");
  const form = new FormData();
  form.append("batch_name", batchName);
  for (const f of files) form.append("files", f);
  state.inFlightAction = true;
  try {
    await api("/api/drive/upload", { method: "POST", body: form });
    if (state.config) state.config.last_batch = batchName;
    $("uploadFilesInput").value = "";
    toast(`开始直传 ${files.length} 首歌曲到 Google Drive，请看右侧实时网速`);
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

function captureUvrControlSnapshot() {
  return {
    stage1Model: $("selStage1Model") ? String($("selStage1Model").value ?? "") : undefined,
    stage2Model: $("selStage2Model") ? String($("selStage2Model").value ?? "") : undefined,
    stage3Model: $("selStage3Model") ? String($("selStage3Model").value ?? "") : undefined,
    outputFormat: $("selUvrFormat") ? String($("selUvrFormat").value ?? "") : undefined,
    autoStop: $("chkUvrAutoStop") ? !!$("chkUvrAutoStop").checked : undefined,
    stage1StemTag: $("inpStage1StemTag") ? String($("inpStage1StemTag").value ?? "") : undefined,
    stage2StemTag: $("inpStage2StemTag") ? String($("inpStage2StemTag").value ?? "") : undefined,
    stage3StemTag: $("inpStage3StemTag") ? String($("inpStage3StemTag").value ?? "") : undefined,
    stage1DiscardFiltered: $("chkStage1DiscardFiltered") ? !!$("chkStage1DiscardFiltered").checked : undefined,
    stage2DiscardFiltered: $("chkStage2DiscardFiltered") ? !!$("chkStage2DiscardFiltered").checked : undefined,
    stage3DiscardFiltered: $("chkStage3DiscardFiltered") ? !!$("chkStage3DiscardFiltered").checked : undefined,
  };
}

function buildStageModelOptions(choices, currentModel) {
  const opts = (choices || []).map((x) => ({ value: x.id, label: x.label }));
  const cur = typeof currentModel === "string" ? currentModel : "";
  if (cur && !opts.some((o) => o.value === cur)) {
    opts.push({ value: cur, label: `${cur}（当前配置）` });
  }
  return opts;
}

function syncUvrConfigToUI(cfg, submittedSnapshot = null) {
  if (!cfg) return;
  const uvr = cfg.uvr || {};
  const canApply = (el, snapVal, isCheck = false) => {
    if (!el) return false;
    if (!submittedSnapshot) return true;
    const curVal = isCheck ? !!el.checked : String(el.value ?? "");
    return curVal === snapVal;
  };
  if (canApply($("selStage1Model"), submittedSnapshot?.stage1Model)) {
    populateSelect($("selStage1Model"), buildStageModelOptions(state.uvrChoices.stage1, uvr.stage1_vocal_model), uvr.stage1_vocal_model);
  }
  if (canApply($("selStage2Model"), submittedSnapshot?.stage2Model)) {
    populateSelect($("selStage2Model"), buildStageModelOptions(state.uvrChoices.stage2, uvr.stage2_karaoke_model), uvr.stage2_karaoke_model);
  }
  if (canApply($("selStage3Model"), submittedSnapshot?.stage3Model)) {
    populateSelect($("selStage3Model"), buildStageModelOptions(state.uvrChoices.stage3, uvr.stage3_dereverb_model), uvr.stage3_dereverb_model);
  }
  if (canApply($("selUvrFormat"), submittedSnapshot?.outputFormat)) {
    $("selUvrFormat").value = uvr.output_format || "WAV";
  }
  if (canApply($("chkUvrAutoStop"), submittedSnapshot?.autoStop, true)) {
    $("chkUvrAutoStop").checked = !!cfg.auto_stop_after_uvr;
  }
  if (canApply($("inpStage1StemTag"), submittedSnapshot?.stage1StemTag)) {
    $("inpStage1StemTag").value = uvr.stage1_stem_tag || "";
  }
  if (canApply($("inpStage2StemTag"), submittedSnapshot?.stage2StemTag)) {
    $("inpStage2StemTag").value = uvr.stage2_stem_tag || "";
  }
  if (canApply($("inpStage3StemTag"), submittedSnapshot?.stage3StemTag)) {
    $("inpStage3StemTag").value = uvr.stage3_stem_tag || "";
  }
  if (canApply($("chkStage1DiscardFiltered"), submittedSnapshot?.stage1DiscardFiltered, true)) {
    $("chkStage1DiscardFiltered").checked = !!uvr.stage1_discard_filtered;
  }
  if (canApply($("chkStage2DiscardFiltered"), submittedSnapshot?.stage2DiscardFiltered, true)) {
    $("chkStage2DiscardFiltered").checked = !!uvr.stage2_discard_filtered;
  }
  if (canApply($("chkStage3DiscardFiltered"), submittedSnapshot?.stage3DiscardFiltered, true)) {
    $("chkStage3DiscardFiltered").checked = !!uvr.stage3_discard_filtered;
  }
}

function applyUvrInputsToConfig(targetCfg) {
  if (!targetCfg) return targetCfg;
  if (!targetCfg.uvr || typeof targetCfg.uvr !== "object") targetCfg.uvr = {};
  if ($("selStage1Model") && $("selStage1Model").value) targetCfg.uvr.stage1_vocal_model = $("selStage1Model").value;
  if ($("selStage2Model") && $("selStage2Model").value) targetCfg.uvr.stage2_karaoke_model = $("selStage2Model").value;
  if ($("selStage3Model") && $("selStage3Model").value) targetCfg.uvr.stage3_dereverb_model = $("selStage3Model").value;
  if ($("selUvrFormat") && $("selUvrFormat").value) targetCfg.uvr.output_format = $("selUvrFormat").value;
  if ($("chkUvrAutoStop")) targetCfg.auto_stop_after_uvr = !!$("chkUvrAutoStop").checked;
  if ($("inpStage1StemTag")) targetCfg.uvr.stage1_stem_tag = String($("inpStage1StemTag").value ?? "").trim();
  if ($("inpStage2StemTag")) targetCfg.uvr.stage2_stem_tag = String($("inpStage2StemTag").value ?? "").trim();
  if ($("inpStage3StemTag")) targetCfg.uvr.stage3_stem_tag = String($("inpStage3StemTag").value ?? "").trim();
  if ($("chkStage1DiscardFiltered")) targetCfg.uvr.stage1_discard_filtered = !!$("chkStage1DiscardFiltered").checked;
  if ($("chkStage2DiscardFiltered")) targetCfg.uvr.stage2_discard_filtered = !!$("chkStage2DiscardFiltered").checked;
  if ($("chkStage3DiscardFiltered")) targetCfg.uvr.stage3_discard_filtered = !!$("chkStage3DiscardFiltered").checked;
  return targetCfg;
}

async function saveUvrConfig() {
  if (!state.config) return null;
  const submittedSnapshot = captureUvrControlSnapshot();
  const nextCfg = applyUvrInputsToConfig(structuredClone(state.config));
  const res = await api("/api/config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(nextCfg),
  });
  if (res && res.config) {
    state.config = res.config;
    state.hasRcloneClientSecret = Boolean(res.has_rclone_client_secret);
    syncUvrConfigToUI(res.config, submittedSnapshot);
  }
  return res?.config || nextCfg;
}

async function runUvr() {
  if (state.inFlightAction || state.savingGrouping) return;
  if (!state.activeBatch) return toast("请先在第 1 步选中批次", "err");
  const stages = [];
  if ($("chkStage1").checked) stages.push(1);
  if ($("chkStage2").checked) stages.push(2);
  if ($("chkStage3").checked) stages.push(3);
  if (!stages.length) return toast("请至少勾选一个分离阶段", "err");
  state.inFlightAction = true;
  resetProgressCtx("uvr", stages.length, 1);
  try {
    const savedCfg = await saveUvrConfig();
    if (state.config) state.config.last_batch = state.activeBatch;
    await api("/api/uvr/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        batch_name: state.activeBatch,
        stages,
        overwrite: $("chkUvrOverwrite").checked,
        auto_stop: savedCfg ? !!savedCfg.auto_stop_after_uvr : $("chkUvrAutoStop").checked,
      }),
    });
    toast("三段分离已启动，请看右侧实时日志");
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

function collectApplioGroup(group) {
  const pthPath = $(`${group}Model`).value;
  const found = state.applioModels.find((m) => m.pth_path === pthPath);
  const formantPreset = $(`${group}FormantPreset`).value;
  return {
    group,
    enabled: $(`${group}Enabled`).checked,
    pth_path: pthPath,
    index_path: found ? found.index_path : "",
    preset_name: $(`${group}Preset`).value,
    formant_preset: formantPreset,
    pitch: Math.round(numVal(`${group}Pitch`, 0)),
    index_rate: numVal(`${group}IndexRate`, 0.75),
    rms_mix_rate: numVal(`${group}RmsRate`, 0.25),
    protect: numVal(`${group}Protect`, 0.33),
    f0_method: $(`${group}F0`).value || "rmvpe",
    export_format: "WAV",
    embedder_model: "contentvec",
    formant_shifting: formantPreset !== "none",
    formant_qfrency: numVal(`${group}Qfrency`, 1.0),
    formant_timbre: numVal(`${group}Timbre`, 1.0),
  };
}

async function saveApplioAutoStopConfig() {
  if (!state.config) return;
  const nextVal = $("chkApplioAutoStop").checked;
  const payload = structuredClone(state.config);
  payload.auto_stop_after_applio = nextVal;
  const savePromise = api("/api/config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((res) => {
    if (res?.config) {
      state.config = res.config;
      state.hasRcloneClientSecret = Boolean(res.has_rclone_client_secret);
    } else if (state.config) {
      state.config.auto_stop_after_applio = nextVal;
    }
  });
  state.pendingApplioAutoStopSave = savePromise;
  try {
    await savePromise;
  } finally {
    if (state.pendingApplioAutoStopSave === savePromise) {
      state.pendingApplioAutoStopSave = null;
    }
  }
}

async function runApplio() {
  if (state.inFlightAction || state.savingGrouping) return;
  if (!state.activeBatch) return toast("请先在第 1 步选中批次", "err");
  const targetBatch = state.activeBatch;
  const groups = [collectApplioGroup("female"), collectApplioGroup("male")];
  const enabled = groups.filter((g) => g.enabled);
  if (!enabled.length) return toast("请先在第 3 步完成男女声分组并启用至少一组", "err");
  for (const g of enabled) {
    if (!g.pth_path) {
      return toast(`请先为【${g.group === "female" ? "女声批" : "男声批"}】选择 AI 翻唱模型`, "err");
    }
  }
  state.inFlightAction = true;
  try {
    if (state.pendingApplioAutoStopSave) {
      await state.pendingApplioAutoStopSave.catch(() => {});
    }
    if (state.config && state.config.auto_stop_after_applio !== $("chkApplioAutoStop").checked) {
      await saveApplioAutoStopConfig();
    }
    if (state.activeBatch !== targetBatch) {
      return toast("当前批次已切换，已取消本次翻唱，请核对新批次后再试。", "err");
    }
    if (state.hasUnsavedGrouping) {
      toast("检测到第 3 步分组尚未保存，正在自动同步到 Google 云盘...");
      const savedOk = await saveGenderGrouping();
      if (!savedOk) return;
    }
    if (state.activeBatch !== targetBatch) {
      return toast("等待分组保存期间当前批次已切换，已取消本次翻唱，请重新确认新批次。", "err");
    }
    const savedCounts = {
      female: state.dryVocals.filter((f) => f.group === "female").length,
      male: state.dryVocals.filter((f) => f.group === "male").length,
    };
    const activeNonEmpty = enabled.filter((g) => savedCounts[g.group] > 0);
    if (state.dryVocals.length > 0 && activeNonEmpty.length === 0) {
      return toast("当前启用的男/女声分组下在云盘中还没有干音，请先在第 3 步分配并保存分组。", "err");
    }

    resetProgressCtx("applio", 1, Math.max(1, activeNonEmpty.length || enabled.length));
    await api("/api/applio/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        batch_name: state.activeBatch,
        groups,
        overwrite: $("chkApplioOverwrite").checked,
        append_model_name: $("chkAppendModelName").checked,
        auto_stop: $("chkApplioAutoStop").checked,
      }),
    });
    if (state.config) {
      state.config.last_batch = state.activeBatch;
      for (const g of enabled) {
        if (g.group === "female") state.config.last_female_model = g.pth_path;
        if (g.group === "male") state.config.last_male_model = g.pth_path;
      }
    }
    toast("Applio 批量翻唱已启动，请看右侧日志");
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

function renderOutputs(skipStatusSync = false) {
  const list = $("outputList");
  if (state.loadingBatchDetail) {
    list.innerHTML = `<div class="muted">正在从 Google Drive 读取成品列表...</div>`;
    if (!skipStatusSync) renderStatus(state.status, state.activeJob);
    return;
  }
  if (!state.outputs.length) {
    list.innerHTML = `<div class="muted">暂无成品（完成后可直接去云盘 <code>推理后音频/${escapeHtml(state.activeBatch || "-")}</code> 下载，也可点右上角高速直下到本地）。</div>`;
    if (!skipStatusSync) renderStatus(state.status, state.activeJob);
    return;
  }
  list.innerHTML = "";
  for (const f of state.outputs) {
    const title = extractSongTitle(f.filename);
    const div = document.createElement("div");
    div.className = "output-row";

    const info = document.createElement("div");
    info.className = "output-info";
    info.innerHTML = `<strong title="${escapeHtml(f.filename)}">${escapeHtml(title)}</strong><small title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}</small>`;
    div.appendChild(info);

    const actions = document.createElement("div");
    actions.className = "output-actions";

    const sizeEl = document.createElement("span");
    sizeEl.className = "output-size";
    sizeEl.textContent = `${f.size_mb} MB`;
    actions.appendChild(sizeEl);

    div.appendChild(actions);
    list.appendChild(div);
  }
  if (!skipStatusSync) renderStatus(state.status, state.activeJob);
}

async function loadOutputs(silent = false) {
  if (!state.activeBatch) return;
  const reqBatch = state.activeBatch;
  try {
    const data = await api(`/api/drive/outputs?batch_name=${encodeURIComponent(reqBatch)}`);
    if (reqBatch !== state.activeBatch) return;
    state.outputs = data.files || [];
    const curBatch = state.batches.find((b) => b.name === reqBatch);
    if (curBatch) {
      curBatch.output_count = state.outputs.length;
      curBatch.has_output = state.outputs.length > 0;
    }
    $("outputsPathHint").textContent = `${data.output_dir}（共 ${state.outputs.length} 首）`;
    renderBatches();
    renderOutputs();
  } catch (err) {
    if (!silent) toast(err.message, "err");
  }
}

async function pickLocalFolder(targetInputId) {
  const input = $(targetInputId);
  const current = input ? input.value.trim() : "";
  try {
    const data = await api("/api/local/pick-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ initial_dir: current || null, save_as_default: true }),
    });
    if (data.path) {
      $("downloadDirInput").value = data.path;
      $("cfgDownloadDir").value = data.path;
      if (state.config) state.config.download_dir = data.path;
      toast(`已设置下载目录：${data.path}`);
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

async function downloadOutputs() {
  if (state.inFlightAction) return;
  if (!state.activeBatch) return;
  const targetDir = $("downloadDirInput").value.trim() || state.config?.download_dir || "";
  const createSub = $("chkCreateBatchSubdir").checked;
  state.inFlightAction = true;
  try {
    const res = await api("/api/drive/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        batch_name: state.activeBatch,
        target_dir: targetDir || null,
        create_batch_subfolder: createSub,
        open_folder: true,
      }),
    });
    if (targetDir && state.config) {
      state.config.download_dir = targetDir;
      $("cfgDownloadDir").value = targetDir;
    }
    toast(`正在直下成品到 ${res.dest_dir || targetDir}，完成后会自动打开文件夹`);
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

function syncConfigToUI(isInitial = false) {
  const cfg = state.config;
  if (!cfg) return;
  syncUvrConfigToUI(cfg);
  $("chkApplioAutoStop").checked = !!cfg.auto_stop_after_applio;

  if (isInitial) {
    const presetItems = Object.entries(state.applioPresets).map(([k, v]) => ({ value: k, label: v.label || k }));
    const formantItems = Object.entries(state.formantPresets).map(([k, v]) => ({ value: k, label: v.label || k }));
    populateSelect($("femalePreset"), presetItems, "Music");
    populateSelect($("malePreset"), presetItems, "Music");
    populateSelect($("femaleFormantPreset"), formantItems, "none");
    populateSelect($("maleFormantPreset"), formantItems, "m2f");
    applyPresetToGroup("female", "Music");
    applyPresetToGroup("male", "Music");
    applyFormantToGroup("female", "none");
    applyFormantToGroup("male", "m2f");
  }

  $("cfgProxy").value = cfg.proxy_url || "";
  $("cfgGpu").value = cfg.gpu_type || "T4";
  $("cfgDownloadDir").value = cfg.download_dir || "";
  $("downloadDirInput").value = cfg.download_dir || "";
  $("cfgMusicDir").value = cfg.folders.music_dir;
  $("cfgVocalDir").value = cfg.folders.vocal_sep_dir;
  $("cfgDeharmDir").value = cfg.folders.deharmony_dir;
  $("cfgDerevDir").value = cfg.folders.dereverb_dir;
  $("cfgOutDir").value = cfg.folders.output_dir;
  $("cfgApplioDir").value = cfg.folders.applio_backup_dir;
  const prevCfgRepo = state.lastConfigHfRepo || "";
  const nextCfgRepo = (cfg.hf_model_repo || "").trim();
  const savedRepos = getSavedHfRepos();
  const fallbackQuick = nextCfgRepo || (savedRepos[0]?.url || "");
  const prevQuickRepo = (state.selectedHfQuickRepo || "").trim();
  let nextQuickRepo = prevQuickRepo;
  if (isInitial || !prevQuickRepo) {
    nextQuickRepo = fallbackQuick;
  } else {
    const prevNorm = normalizeHfRepoIdentity(prevQuickRepo);
    const matchedSaved = savedRepos.find(
      (it) => it.url === prevQuickRepo || (prevNorm && normalizeHfRepoIdentity(it.url) === prevNorm)
    );
    if (!matchedSaved) {
      nextQuickRepo = fallbackQuick;
    } else if (
      prevCfgRepo !== nextCfgRepo
      && prevCfgRepo
      && normalizeHfRepoIdentity(prevCfgRepo) === prevNorm
    ) {
      nextQuickRepo = fallbackQuick;
    } else {
      nextQuickRepo = matchedSaved.url;
    }
  }
  state.lastConfigHfRepo = nextCfgRepo;
  state.selectedHfQuickRepo = nextQuickRepo;
  if (!$("settingsModal") || $("settingsModal").classList.contains("hidden")) {
    initSettingsHfReposDraft();
  }
  if ($("hfRepoUrl")) {
    const curInput = $("hfRepoUrl").value.trim();
    if ((!curInput || curInput === prevCfgRepo) && nextCfgRepo) {
      $("hfRepoUrl").value = nextCfgRepo;
    } else if (!nextCfgRepo && curInput === prevCfgRepo) {
      $("hfRepoUrl").value = "";
    }
  }
  const quickChanged = !isInitial && (
    normalizeHfRepoIdentity(prevQuickRepo) !== normalizeHfRepoIdentity(nextQuickRepo)
    || (prevCfgRepo !== nextCfgRepo && !nextQuickRepo)
  );
  if (quickChanged) {
    invalidateHfInspect();
    if ($("chkHfQuickDownload")?.checked && nextQuickRepo) {
      inspectHfRepo(nextQuickRepo, "quick", false, true);
    }
  } else if (isInitial && $("chkHfQuickDownload")?.checked && nextQuickRepo && !state.hfInspect && !state.hfInspectLoading) {
    inspectHfRepo(nextQuickRepo, "quick", false, true);
  }
  if (cfg.last_batch && !state.activeBatch) state.activeBatch = cfg.last_batch;
  syncDriveFolderHints();
  syncHfQuickUI();
  syncHfSaveRepoHint();
  updateHfImportBtnState();
  $("cfgClientId").value = cfg.rclone_client_id || "";
  $("cfgClientSecret").value = "";
  $("cfgClientSecret").placeholder = state.hasRcloneClientSecret ? "已保存，留空保持不变" : "可选";
  syncRcloneOAuthUI();
}

function setOAuthJsonMsg(text = "", kind = "info") {
  const box = $("cfgOAuthJsonMsg");
  if (!box) return;
  box.classList.remove("hidden", "is-ok", "is-warn", "is-err");
  if (!text) {
    box.textContent = "";
    box.classList.add("hidden");
    return;
  }
  box.textContent = text;
  if (kind === "ok" || kind === "warn" || kind === "err") {
    box.classList.add(`is-${kind}`);
  }
}

function parseGoogleOAuthClientJson(rawText) {
  let parsed = null;
  try {
    parsed = JSON.parse(String(rawText || ""));
  } catch (_) {
    return {
      ok: false,
      message: "JSON 文件格式无效，请选择从 Google Cloud Console 下载的 OAuth 客户端 JSON 文件。",
    };
  }
  if (!parsed || typeof parsed !== "object") {
    return { ok: false, message: "JSON 内容格式无效，请检查 OAuth 客户端配置文件。" };
  }
  if (parsed.web && !parsed.installed) {
    return {
      ok: false,
      message: "检测到这是「Web 应用」凭据，rclone 需要选择「桌面应用 (Desktop app)」，请回 Google Cloud 重新创建。",
    };
  }
  if (parsed.installed && typeof parsed.installed === "object") {
    const cid = String(parsed.installed.client_id || "").trim();
    const csec = String(parsed.installed.client_secret || "").trim();
    if (!cid || !csec) {
      return { ok: false, message: "JSON 中缺少 installed.client_id 或 installed.client_secret 字段。" };
    }
    return {
      ok: true,
      client_id: cid,
      client_secret: csec,
      message: "已自动填入 Client ID 与 Client Secret，保存设置并重新授权后生效",
    };
  }
  return { ok: false, message: "未在 JSON 中找到桌面应用 (installed) OAuth 凭据字段。" };
}

function validateOAuthInputSoftHint() {
  const cid = ($("cfgClientId")?.value || "").trim();
  const csec = ($("cfgClientSecret")?.value || "").trim();
  if (!cid && !csec) {
    setOAuthJsonMsg("");
    return;
  }
  if (cid.startsWith("GOCSPX-")) {
    setOAuthJsonMsg("检测到 Client ID 似乎填写成了 Client Secret（以 GOCSPX- 开头），请检查是否填反。", "warn");
    return;
  }
  if (csec.endsWith(".apps.googleusercontent.com")) {
    setOAuthJsonMsg("检测到 Client Secret 似乎填写成了 Client ID，请检查是否填反。", "warn");
    return;
  }
  if (cid && !cid.endsWith(".apps.googleusercontent.com")) {
    setOAuthJsonMsg("提示：Google 桌面端 OAuth Client ID 通常以 .apps.googleusercontent.com 结尾（如为占位测试可忽略）。", "warn");
    return;
  }
  setOAuthJsonMsg("");
}

function syncRcloneOAuthUI() {
  const badge = $("rcloneOAuthStatusBadge");
  const reauthBtn = $("btnReauthFromSettings");
  if (!badge) return;
  const gd = state.status?.gdrive;
  const mode = gd?.oauth_mode || "";
  badge.classList.remove("oauth-badge-shared", "oauth-badge-custom", "oauth-badge-pending", "oauth-badge-unlinked");
  const isPending = mode === "pending_reauth" || !!gd?.oauth_reauth_pending;
  if (isPending) {
    badge.textContent = "⚠️ 新凭据已保存，需重新授权";
    badge.classList.add("oauth-badge-pending");
    if (reauthBtn) reauthBtn.classList.remove("hidden");
  } else if (mode === "custom_active" || (!mode && gd?.using_custom_client_id && gd?.connected)) {
    badge.textContent = "自备凭据（已生效）";
    badge.classList.add("oauth-badge-custom");
    if (reauthBtn) reauthBtn.classList.add("hidden");
  } else if (mode === "unlinked" || (!mode && gd && gd.installed !== false && !gd.connected && !gd.checking && !gd.error)) {
    badge.textContent = "尚未授权";
    badge.classList.add("oauth-badge-unlinked");
    if (reauthBtn) reauthBtn.classList.add("hidden");
  } else {
    badge.textContent = "默认公共通道";
    badge.classList.add("oauth-badge-shared");
    if (reauthBtn) reauthBtn.classList.add("hidden");
  }
}

function isDraftRepoDefault(url) {
  const cleanUrl = String(url || "").trim();
  const defUrl = String(state.settingsHfDefaultUrl || "").trim();
  if (!cleanUrl || !defUrl) return false;
  if (cleanUrl === defUrl) return true;
  const n1 = normalizeHfRepoIdentity(cleanUrl);
  const n2 = normalizeHfRepoIdentity(defUrl);
  return !!n1 && n1 === n2;
}

function initSettingsHfReposDraft() {
  state.settingsHfReposDraft = getSavedHfRepos().map((it) => ({
    name: it.name || "",
    url: it.url || "",
  }));
  const cfgDefault = getConfiguredHfRepo();
  if (state.settingsHfReposDraft.length === 0) {
    state.settingsHfDefaultUrl = "";
  } else {
    const matched = state.settingsHfReposDraft.find((it) => {
      if (it.url === cfgDefault) return true;
      const n1 = normalizeHfRepoIdentity(it.url);
      const n2 = normalizeHfRepoIdentity(cfgDefault);
      return !!n1 && n1 === n2;
    });
    state.settingsHfDefaultUrl = matched ? matched.url : state.settingsHfReposDraft[0].url;
  }
  state.settingsHfEditIdx = -1;
  if ($("cfgHfRepoNewName")) $("cfgHfRepoNewName").value = "";
  if ($("cfgHfRepoNewUrl")) $("cfgHfRepoNewUrl").value = "";
  renderSettingsHfReposList();
}

async function detectHfRepoName(rawUrl, btnEl = null) {
  const url = String(rawUrl || "").trim();
  if (!url) {
    toast("请先填写 Hugging Face 模型仓库地址", "err");
    return null;
  }
  if (!isValidHfRepoUrlFormat(url)) {
    toast("无法识别的 Hugging Face 仓库地址，请填写如 https://huggingface.co/用户名/仓库名", "err");
    return null;
  }
  const origText = btnEl ? btnEl.textContent : "";
  if (btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = "识别中...";
  }
  try {
    const res = await api("/api/hf/suggest-name", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo_url: url }),
    });
    const name = String(res?.suggested_repo_name || "").trim();
    if (!name) {
      toast("该仓库暂无可识别的中/英文介绍或标签，请手动填写备注名", "warn");
      return "";
    }
    return name;
  } catch (err) {
    toast(err.message, "err");
    return null;
  } finally {
    if (btnEl) {
      btnEl.disabled = false;
      btnEl.textContent = origText;
    }
  }
}

function validateSettingsHfRepoFields(rawName, rawUrl, ignoreIdx = -1) {
  const name = String(rawName || "").trim();
  const url = String(rawUrl || "").trim();
  if (/[\r\n]/.test(name) || name.length > 64) {
    toast("仓库备注名不能包含换行，且长度不能超过 64 个字符", "err");
    return null;
  }
  if (!url) {
    toast("请填写 Hugging Face 模型仓库地址", "err");
    return null;
  }
  if (/[\r\n]/.test(url) || url.length > 512) {
    toast("仓库地址不能包含换行，且长度不能超过 512 个字符", "err");
    return null;
  }
  if (!isValidHfRepoUrlFormat(url)) {
    toast("无法识别的 Hugging Face 仓库地址，请填写如 https://huggingface.co/用户名/仓库名", "err");
    return null;
  }
  const normUrl = normalizeHfRepoIdentity(url);
  const dupIdx = state.settingsHfReposDraft.findIndex(
    (it, i) => i !== ignoreIdx && normalizeHfRepoIdentity(it.url) === normUrl
  );
  if (dupIdx !== -1) {
    toast("该 Hugging Face 仓库地址已在列表中（同仓库不同子目录可分别保存）", "err");
    return null;
  }
  return { name, url };
}

function addHfRepoToDraft(rawName, rawUrl) {
  if (state.settingsHfEditIdx !== -1 && !commitActiveSettingsHfEdit()) return false;
  if (state.settingsHfReposDraft.length >= 50) {
    toast("保存的模型仓库数量不能超过 50 个", "err");
    return false;
  }
  const validated = validateSettingsHfRepoFields(rawName, rawUrl, -1);
  if (!validated) return false;
  state.settingsHfReposDraft.push(validated);
  if (state.settingsHfReposDraft.length === 1 || !state.settingsHfDefaultUrl) {
    state.settingsHfDefaultUrl = validated.url;
  }
  state.settingsHfEditIdx = -1;
  if ($("cfgHfRepoNewName")) $("cfgHfRepoNewName").value = "";
  if ($("cfgHfRepoNewUrl")) $("cfgHfRepoNewUrl").value = "";
  renderSettingsHfReposList();
  return true;
}

function commitActiveSettingsHfEdit() {
  const idx = state.settingsHfEditIdx;
  if (idx < 0 || idx >= state.settingsHfReposDraft.length) return true;
  const nameEl = $(`cfgHfEditName_${idx}`);
  const urlEl = $(`cfgHfEditUrl_${idx}`);
  if (!urlEl) {
    state.settingsHfEditIdx = -1;
    return true;
  }
  const validated = validateSettingsHfRepoFields(nameEl ? nameEl.value : "", urlEl.value, idx);
  if (!validated) return false;
  const wasDefault = isDraftRepoDefault(state.settingsHfReposDraft[idx].url);
  state.settingsHfReposDraft[idx] = validated;
  if (wasDefault) state.settingsHfDefaultUrl = validated.url;
  state.settingsHfEditIdx = -1;
  renderSettingsHfReposList();
  return true;
}

function syncBlankDraftRepoName(targetUrl, newName) {
  const cleanName = String(newName || "").trim();
  if (!cleanName) return;
  const targetNorm = normalizeHfRepoIdentity(targetUrl);
  const draftIdx = state.settingsHfReposDraft.findIndex(
    (it) => it.url === targetUrl || (targetNorm && normalizeHfRepoIdentity(it.url) === targetNorm)
  );
  if (draftIdx === -1 || (state.settingsHfReposDraft[draftIdx].name || "").trim()) return;
  if (state.settingsHfEditIdx === draftIdx) {
    const liveNameEl = $(`cfgHfEditName_${draftIdx}`);
    const liveUrlEl = $(`cfgHfEditUrl_${draftIdx}`);
    const liveUrl = liveUrlEl ? liveUrlEl.value.trim() : state.settingsHfReposDraft[draftIdx].url;
    const sameTarget = liveUrl === targetUrl || (targetNorm && normalizeHfRepoIdentity(liveUrl) === targetNorm);
    if (sameTarget && liveNameEl && !liveNameEl.value.trim()) {
      state.settingsHfReposDraft[draftIdx].name = cleanName;
      liveNameEl.value = cleanName;
    }
    return;
  }
  state.settingsHfReposDraft[draftIdx].name = cleanName;
  renderSettingsHfReposListPreservingEdit();
}

function renderSettingsHfReposListPreservingEdit() {
  const editIdx = state.settingsHfEditIdx;
  const pendingEdit = editIdx !== -1
    ? {
        name: $(`cfgHfEditName_${editIdx}`)?.value ?? null,
        url: $(`cfgHfEditUrl_${editIdx}`)?.value ?? null,
      }
    : null;
  renderSettingsHfReposList();
  if (pendingEdit && state.settingsHfEditIdx === editIdx) {
    if (pendingEdit.name !== null && $(`cfgHfEditName_${editIdx}`)) {
      $(`cfgHfEditName_${editIdx}`).value = pendingEdit.name;
    }
    if (pendingEdit.url !== null && $(`cfgHfEditUrl_${editIdx}`)) {
      $(`cfgHfEditUrl_${editIdx}`).value = pendingEdit.url;
    }
  }
}

function renderSettingsHfReposList() {
  const list = $("cfgHfRepoList");
  if (!list) return;
  list.innerHTML = "";
  const items = state.settingsHfReposDraft || [];
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "hf-repo-empty";
    empty.textContent = "暂无已保存仓库，可在上方输入仓库地址并点“添加”。";
    list.appendChild(empty);
    return;
  }

  items.forEach((item, idx) => {
    const row = document.createElement("div");
    const isDef = isDraftRepoDefault(item.url);
    row.className = isDef ? "hf-repo-item is-default" : "hf-repo-item";

    if (state.settingsHfEditIdx === idx) {
      const editWrap = document.createElement("div");
      editWrap.className = "hf-repo-edit-grid";
      const inputs = document.createElement("div");
      inputs.className = "hf-repo-edit-inputs";

      const nameIn = document.createElement("input");
      nameIn.type = "text";
      nameIn.id = `cfgHfEditName_${idx}`;
      nameIn.className = "input input-sm hf-repo-name-input";
      nameIn.maxLength = 64;
      nameIn.placeholder = "备注名（可选）";
      nameIn.value = item.name || "";

      const urlIn = document.createElement("input");
      urlIn.type = "text";
      urlIn.id = `cfgHfEditUrl_${idx}`;
      urlIn.className = "input input-sm flex-1";
      urlIn.maxLength = 512;
      urlIn.placeholder = "https://huggingface.co/用户名/仓库名/tree/main";
      urlIn.value = item.url || "";

      inputs.appendChild(nameIn);
      inputs.appendChild(urlIn);

      const editActs = document.createElement("div");
      editActs.className = "hf-repo-item-actions";
      const btnAutoEdit = document.createElement("button");
      btnAutoEdit.type = "button";
      btnAutoEdit.className = "btn btn-ghost btn-xs";
      btnAutoEdit.textContent = "自动识别";
      btnAutoEdit.title = "读取仓库 README 与标签自动识别备注名";
      btnAutoEdit.onclick = async () => {
        const liveUrlBefore = $(`cfgHfEditUrl_${idx}`) || urlIn;
        const liveNameBefore = $(`cfgHfEditName_${idx}`) || nameIn;
        const targetUrl = liveUrlBefore.value.trim();
        const startName = liveNameBefore.value;
        const detected = await detectHfRepoName(targetUrl, btnAutoEdit);
        if (detected === null || !detected) return;
        const liveUrlAfter = $(`cfgHfEditUrl_${idx}`);
        const liveNameAfter = $(`cfgHfEditName_${idx}`);
        if (
          state.settingsHfEditIdx !== idx
          || !liveUrlAfter
          || !liveNameAfter
          || liveUrlAfter.value.trim() !== targetUrl
          || liveNameAfter.value !== startName
        ) {
          return;
        }
        liveNameAfter.value = detected;
        toast(`已识别备注名：${detected}`);
      };

      const btnSaveEdit = document.createElement("button");
      btnSaveEdit.type = "button";
      btnSaveEdit.className = "btn btn-primary btn-xs";
      btnSaveEdit.textContent = "确定";
      btnSaveEdit.onclick = () => commitActiveSettingsHfEdit();

      const btnCancelEdit = document.createElement("button");
      btnCancelEdit.type = "button";
      btnCancelEdit.className = "btn btn-ghost btn-xs";
      btnCancelEdit.textContent = "取消";
      btnCancelEdit.onclick = () => {
        state.settingsHfEditIdx = -1;
        renderSettingsHfReposList();
      };
      editActs.appendChild(btnAutoEdit);
      editActs.appendChild(btnSaveEdit);
      editActs.appendChild(btnCancelEdit);

      editWrap.appendChild(inputs);
      editWrap.appendChild(editActs);
      row.appendChild(editWrap);
      list.appendChild(row);
      return;
    }

    const info = document.createElement("div");
    info.className = "hf-repo-item-info";
    const title = document.createElement("div");
    title.className = "hf-repo-item-title";
    const nameSpan = document.createElement("span");
    nameSpan.className = "hf-repo-item-name";
    nameSpan.textContent = item.name ? item.name : formatHfRepoShort(item.url);
    nameSpan.title = item.url;
    title.appendChild(nameSpan);
    if (isDef) {
      const defTag = document.createElement("span");
      defTag.className = "hf-repo-default-tag";
      defTag.textContent = "默认";
      title.appendChild(defTag);
    }
    const urlSpan = document.createElement("div");
    urlSpan.className = "hf-repo-item-url";
    urlSpan.textContent = item.url;
    urlSpan.title = item.url;

    info.appendChild(title);
    info.appendChild(urlSpan);

    const actions = document.createElement("div");
    actions.className = "hf-repo-item-actions";
    if (!isDef) {
      const btnDef = document.createElement("button");
      btnDef.type = "button";
      btnDef.className = "btn btn-secondary btn-xs";
      btnDef.textContent = "设为默认";
      btnDef.onclick = () => {
        if (state.settingsHfEditIdx !== -1 && !commitActiveSettingsHfEdit()) return;
        state.settingsHfDefaultUrl = state.settingsHfReposDraft[idx]?.url || item.url;
        renderSettingsHfReposList();
      };
      actions.appendChild(btnDef);
    }

    if (!(item.name || "").trim()) {
      const btnAutoRow = document.createElement("button");
      btnAutoRow.type = "button";
      btnAutoRow.className = "btn btn-ghost btn-xs";
      btnAutoRow.textContent = "自动识别";
      btnAutoRow.title = "读取仓库 README 与标签自动识别备注名";
      btnAutoRow.onclick = async () => {
        if (state.settingsHfEditIdx !== -1 && !commitActiveSettingsHfEdit()) return;
        const targetUrl = item.url;
        const targetNorm = normalizeHfRepoIdentity(targetUrl);
        const detected = await detectHfRepoName(targetUrl, btnAutoRow);
        if (detected === null || !detected) return;
        const matchedIdx = state.settingsHfReposDraft.findIndex(
          (it) => it.url === targetUrl || (targetNorm && normalizeHfRepoIdentity(it.url) === targetNorm)
        );
        if (
          matchedIdx !== -1
          && state.settingsHfEditIdx !== matchedIdx
          && !(state.settingsHfReposDraft[matchedIdx].name || "").trim()
        ) {
          state.settingsHfReposDraft[matchedIdx].name = detected;
          renderSettingsHfReposListPreservingEdit();
          toast(`已识别备注名：${detected}（点击底部「保存设置」后生效）`);
        }
      };
      actions.appendChild(btnAutoRow);
    }

    const btnEdit = document.createElement("button");
    btnEdit.type = "button";
    btnEdit.className = "btn btn-ghost btn-xs";
    btnEdit.textContent = "编辑";
    btnEdit.onclick = () => {
      if (state.settingsHfEditIdx !== -1 && !commitActiveSettingsHfEdit()) return;
      state.settingsHfEditIdx = idx;
      renderSettingsHfReposList();
    };
    actions.appendChild(btnEdit);

    const btnUp = document.createElement("button");
    btnUp.type = "button";
    btnUp.className = "btn btn-ghost btn-xs";
    btnUp.textContent = "↑";
    btnUp.title = "上移";
    btnUp.disabled = idx === 0;
    btnUp.onclick = () => {
      if (state.settingsHfEditIdx !== -1 && !commitActiveSettingsHfEdit()) return;
      if (idx <= 0) return;
      const copy = state.settingsHfReposDraft;
      [copy[idx - 1], copy[idx]] = [copy[idx], copy[idx - 1]];
      renderSettingsHfReposList();
    };
    actions.appendChild(btnUp);

    const btnDown = document.createElement("button");
    btnDown.type = "button";
    btnDown.className = "btn btn-ghost btn-xs";
    btnDown.textContent = "↓";
    btnDown.title = "下移";
    btnDown.disabled = idx === items.length - 1;
    btnDown.onclick = () => {
      if (state.settingsHfEditIdx !== -1 && !commitActiveSettingsHfEdit()) return;
      if (idx >= state.settingsHfReposDraft.length - 1) return;
      const copy = state.settingsHfReposDraft;
      [copy[idx], copy[idx + 1]] = [copy[idx + 1], copy[idx]];
      renderSettingsHfReposList();
    };
    actions.appendChild(btnDown);

    const btnDel = document.createElement("button");
    btnDel.type = "button";
    btnDel.className = "btn btn-danger btn-xs";
    btnDel.textContent = "删除";
    btnDel.onclick = () => {
      if (state.settingsHfEditIdx !== -1 && !commitActiveSettingsHfEdit()) return;
      const removed = state.settingsHfReposDraft.splice(idx, 1)[0];
      if (removed && isDraftRepoDefault(removed.url)) {
        state.settingsHfDefaultUrl = state.settingsHfReposDraft[0]?.url || "";
      }
      renderSettingsHfReposList();
    };
    actions.appendChild(btnDel);

    row.appendChild(info);
    row.appendChild(actions);
    list.appendChild(row);
  });
}

function openSettingsModal(focusId = "") {
  state.oauthJsonReadSeq += 1;
  initSettingsHfReposDraft();
  if (state.config) {
    if ($("cfgClientId")) $("cfgClientId").value = state.config.rclone_client_id || "";
    if ($("cfgClientSecret")) {
      $("cfgClientSecret").value = "";
      $("cfgClientSecret").placeholder = state.hasRcloneClientSecret ? "已保存，留空保持不变" : "可选";
    }
  }
  if ($("cfgOAuthJsonFile")) $("cfgOAuthJsonFile").value = "";
  setOAuthJsonMsg("");
  syncRcloneOAuthUI();
  if (
    $("cfgOAuthDetails")
    && (state.status?.gdrive?.oauth_reauth_pending || state.status?.gdrive?.oauth_mode === "pending_reauth")
  ) {
    $("cfgOAuthDetails").open = true;
  }
  if ($("settingsModal")) $("settingsModal").classList.remove("hidden");
  if (focusId && $(focusId) && typeof $(focusId).focus === "function") $(focusId).focus();
}

function closeSettingsModal() {
  state.oauthJsonReadSeq += 1;
  if ($("settingsModal")) $("settingsModal").classList.add("hidden");
  initSettingsHfReposDraft();
  if (state.config) {
    if ($("cfgClientId")) $("cfgClientId").value = state.config.rclone_client_id || "";
    if ($("cfgClientSecret")) {
      $("cfgClientSecret").value = "";
      $("cfgClientSecret").placeholder = state.hasRcloneClientSecret ? "已保存，留空保持不变" : "可选";
    }
  }
  if ($("cfgOAuthJsonFile")) $("cfgOAuthJsonFile").value = "";
  setOAuthJsonMsg("");
}

function applyPresetToGroup(group, presetName) {
  const p = state.applioPresets[presetName];
  if (!p) return;
  $(`${group}IndexRate`).value = p.index_rate;
  $(`${group}RmsRate`).value = p.rms_mix_rate;
  $(`${group}Protect`).value = p.protect;
}

function applyFormantToGroup(group, formantKey) {
  if (formantKey === "custom") return;
  const f = state.formantPresets[formantKey];
  if (!f) return;
  $(`${group}Qfrency`).value = f.formant_qfrency;
  $(`${group}Timbre`).value = f.formant_timbre;
}

function connectSSE() {
  const es = new EventSource("/api/events");
  es.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "hello") {
        const isReconnect = state.sseConnectedOnce;
        state.sseConnectedOnce = true;
        if (state.status) state.status.pending_auth = msg.pending_auth || null;
        renderAuthBanner(msg.pending_auth || null);
        updateGuideAndFocus();
        if (isReconnect) refreshStatus();
      } else if (msg.type === "log") {
        appendLog(msg, false);
      } else if (msg.type === "progress") {
        updateJobProgress(msg.payload?.percent ?? null, msg.payload?.detail || "");
      } else if (msg.type === "auth_prompt") {
        if (state.status) {
          state.status.pending_auth = msg.payload;
          renderStatus(state.status, state.activeJob);
        } else {
          renderAuthBanner(msg.payload);
          updateGuideAndFocus();
        }
      } else if (msg.type === "status_refresh") {
        refreshStatus();
      } else if (msg.type === "gpu_idle_warning") {
        state.gpuIdleRemaining = msg.payload?.remaining_sec ?? 180;
        renderGpuGuardBanner();
      } else if (msg.type === "gpu_idle_cleared") {
        state.gpuIdleRemaining = null;
        renderGpuGuardBanner();
      } else if (msg.type === "gpu_idle_stopped") {
        state.gpuIdleRemaining = null;
        if (state.status) {
          state.status.session_active = false;
          state.status.gpu_active = false;
          state.status.orphan_detected = false;
        }
        syncQuotaPolling();
        renderQuotaPills();
        renderGpuGuardBanner();
        toast("Colab GPU 已因长时间闲置自动释放");
        refreshStatus().then((st) => {
          if (st?.logged_in && !st?.checking) {
            refreshColabQuota(true);
          }
        });
      } else if (msg.type === "job") {
        const isNewJob = !state.activeJob || state.activeJob.id !== msg.payload.id;
        if (isNewJob) {
          state.jobProgress = { percent: null, detail: "" };
          if (msg.payload.status === "running") {
            if (state.progressCtx.kind !== msg.payload.kind) {
              resetProgressCtx(msg.payload.kind, 3, 1);
            } else {
              state.progressCtx.stagePos = 0;
              state.progressCtx.groupPos = 0;
            }
          }
        }
        state.activeJob = msg.payload;
        upsertRecentJob(msg.payload);
        renderStatus(state.status, msg.payload);
        if (msg.payload.status === "succeeded") {
          const partial = !!msg.payload.result?.partial_failure;
          toast(
            partial ? `部分完成：${msg.payload.title}（请查看日志）` : `完成：${msg.payload.title}`,
            partial ? "err" : "ok"
          );
          syncAfterJobSucceeded(msg.payload);
        } else if (msg.payload.status === "failed") {
          toast(`失败：${msg.payload.error || msg.payload.title}`, "err");
          refreshStatus();
        } else if (msg.payload.status === "cancelled") {
          toast(`已取消：${msg.payload.title}`);
          refreshStatus();
        }
      }
    } catch (_) {}
  };
  es.onerror = () => {
    es.close();
    setTimeout(connectSSE, 3000);
  };
}

async function installRcloneTool() {
  if (state.inFlightAction) return;
  state.inFlightAction = true;
  try {
    await api("/api/tools/install-rclone", { method: "POST" });
    toast("开始自动下载官方 rclone，请看右侧进度条");
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

async function installColabTool() {
  if (state.inFlightAction) return;
  state.inFlightAction = true;
  try {
    await api("/api/tools/install-colab", { method: "POST" });
    toast("开始通过 uv 安装 google-colab-cli，请看右侧日志");
  } catch (err) {
    toast(err.message, "err");
  } finally {
    state.inFlightAction = false;
  }
}

function bindEvents() {
  $("btnDriveAuth").onclick = async () => {
    if (state.status?.gdrive?.installed === false) {
      return installRcloneTool();
    }
    try {
      const res = await api("/api/drive/auth", { method: "POST" });
      if (res.pending_auth) renderAuthBanner(res.pending_auth);
      toast("已启动 Google Drive 授权，请在浏览器点“允许”");
    } catch (err) {
      toast(err.message, "err");
    }
  };

  $("btnLogin").onclick = async () => {
    if (state.status?.installed === false) {
      $("settingsModal").classList.add("hidden");
      return installColabTool();
    }
    try {
      let loginUrl = "/api/auth/login";
      if (state.status?.logged_in) {
        if (!confirm(`当前已登录 ${state.status.email}，要退出并切换其他 Google 账号吗？`)) return;
        await api("/api/auth/logout", { method: "POST" });
        state.autoLoadedOnce = false;
        state.lastColabEmail = "";
        clearColabQuotaState();
        renderQuotaPills();
      } else if (state.status?.error || state.status?.checking) {
        if (confirm("当前 Colab 登录状态异常或尚未确认，是否先清除本地可能残留的旧账号凭据再登录？")) {
          loginUrl = "/api/auth/login?force_relogin=true";
          state.autoLoadedOnce = false;
          state.lastColabEmail = "";
          clearColabQuotaState();
          renderQuotaPills();
        }
      }
      const res = await api(loginUrl, { method: "POST" });
      if (res.reused_existing && !res.pending_auth) {
        toast("检测到本地已有登录凭据已自动复用，如需换号请在设置中先退出登录");
        refreshStatus();
      }
      if (res.pending_auth) {
        $("settingsModal").classList.add("hidden");
        renderAuthBanner(res.pending_auth);
      }
    } catch (err) {
      toast(err.message, "err");
    }
  };

  $("authBannerLink").onclick = () => markAuthLinkOpened();
  if ($("authBannerLinkQuick")) $("authBannerLinkQuick").onclick = () => markAuthLinkOpened();

  $("btnSubmitAuth").onclick = () => submitAuthConfirmation(false);
  if ($("btnSubmitAuthQuick")) $("btnSubmitAuthQuick").onclick = () => submitAuthConfirmation(false);
  $("authCodeInput").onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitAuthConfirmation(false);
    }
  };

  const buildAuthFallback = () => (
    state.authWatch.url
      ? {
          kind: state.authWatch.kind,
          url: state.authWatch.url,
          prompt_id: state.authWatch.key,
          message: state.authWatch.message,
          auto_probe_remaining: state.authWatch.autoProbeRemaining,
        }
      : null
  );
  if ($("btnMinimizeAuth")) {
    $("btnMinimizeAuth").onclick = () => {
      state.authWatch.minimized = true;
      renderAuthBanner(state.status?.pending_auth || buildAuthFallback());
    };
  }
  const expandAuthModal = () => {
    state.authWatch.minimized = false;
    renderAuthBanner(state.status?.pending_auth || buildAuthFallback());
  };
  if ($("btnExpandAuthModal")) $("btnExpandAuthModal").onclick = expandAuthModal;
  if ($("btnJobAuthResume")) $("btnJobAuthResume").onclick = expandAuthModal;

  const pauseAutoAuth = () => {
    clearAuthWatchTimers();
    state.authWatch.autoPaused = true;
    syncAuthAutoUI();
  };
  const nowAutoAuth = () => submitAuthConfirmation(true);
  if ($("btnPauseAutoAuth")) $("btnPauseAutoAuth").onclick = pauseAutoAuth;
  if ($("btnPauseAutoAuthQuick")) $("btnPauseAutoAuthQuick").onclick = pauseAutoAuth;
  if ($("btnNowAutoAuth")) $("btnNowAutoAuth").onclick = nowAutoAuth;
  if ($("btnNowAutoAuthQuick")) $("btnNowAutoAuthQuick").onclick = nowAutoAuth;

  const doCancelAuth = async () => {
    clearAuthWatchTimers();
    const cancelGen = state.authWatch.generation;
    const cancelledKey = getAuthPromptKey(state.status?.pending_auth) || state.authWatch.key;
    await api("/api/auth/cancel", { method: "POST" }).catch(() => {});
    if (state.authWatch.generation !== cancelGen) {
      renderAuthBanner(state.status?.pending_auth || buildAuthFallback());
      updateGuideAndFocus();
      return;
    }
    const curKey = getAuthPromptKey(state.status?.pending_auth);
    if (state.status && curKey && curKey === cancelledKey) {
      state.status.pending_auth = null;
    }
    renderAuthBanner(state.status?.pending_auth || null);
    updateGuideAndFocus();
  };
  $("btnCancelAuth").onclick = doCancelAuth;
  if ($("btnCancelAuthQuick")) $("btnCancelAuthQuick").onclick = doCancelAuth;

  window.addEventListener("blur", () => {
    handleAuthLeavePage();
    handleExternalDriveLeave();
  });
  window.addEventListener("focus", () => {
    handleAuthReturnToPage();
    handleExternalDriveReturn();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      handleAuthLeavePage();
      handleExternalDriveLeave();
      syncQuotaPolling();
    } else {
      handleAuthReturnToPage();
      handleExternalDriveReturn();
      syncQuotaPolling();
      if (
        state.status?.logged_in
        && !state.status?.checking
        && (state.status?.session_active || state.status?.gpu_active)
        && Date.now() - state.lastQuotaFetchAt >= 60000
      ) {
        refreshColabQuota(false);
      }
    }
  });

  const topbar = typeof document.querySelector === "function" ? document.querySelector(".topbar") : null;
  const syncTopbarHeight = () => {
    if (!topbar || !document.documentElement?.style?.setProperty) return;
    const h = Math.ceil(
      typeof topbar.getBoundingClientRect === "function"
        ? topbar.getBoundingClientRect().height
        : (topbar.offsetHeight || 0)
    );
    if (h > 0) document.documentElement.style.setProperty("--topbar-h", `${h}px`);
  };
  syncTopbarHeight();
  if (topbar && typeof ResizeObserver === "function") {
    new ResizeObserver(syncTopbarHeight).observe(topbar);
  }
  window.addEventListener("resize", syncTopbarHeight);

  if ($("accountPill")) {
    $("accountPill").onclick = () => {
      if (!state.status?.logged_in || state.status?.checking) return;
      refreshColabQuota(true, { manual: true });
    };
  }
  if ($("sessionPill")) {
    $("sessionPill").onclick = () => {
      if (!state.status?.logged_in || state.status?.checking) return;
      refreshColabQuota(true, { manual: true });
    };
  }

  $("btnStartSession").onclick = async () => {
    try {
      await api("/api/session/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mount_drive: true }),
      });
      toast("正在申请 T4 GPU 并挂载云盘...");
    } catch (err) {
      toast(err.message, "err");
    }
  };

  $("btnStopSession").onclick = async () => {
    try {
      const hasUnmanagedOrphan = Array.isArray(state.status?.orphan_endpoints) && state.status.orphan_endpoints.length > 0;
      await api(hasUnmanagedOrphan ? "/api/session/stop?stop_all=true" : "/api/session/stop", { method: "POST" });
      state.gpuIdleRemaining = null;
      if (state.status) {
        state.status.orphan_detected = false;
        state.status.orphan_endpoints = [];
      }
      renderGpuGuardBanner();
      toast("已释放 GPU");
      await refreshStatus();
      if (state.status?.logged_in && !state.status?.checking) {
        refreshColabQuota(true);
      }
    } catch (err) {
      toast(err.message, "err");
    }
  };

  $("btnGpuKeepalive").onclick = async () => {
    try {
      await api("/api/session/keepalive", { method: "POST" });
      state.lastKeepaliveSentAt = Date.now();
      state.gpuIdleRemaining = null;
      const hasUnmanagedOrphan = Array.isArray(state.status?.orphan_endpoints) && state.status.orphan_endpoints.length > 0;
      if (state.status && !hasUnmanagedOrphan) state.status.orphan_detected = false;
      renderGpuGuardBanner();
      toast("已确认继续使用，GPU 空闲计时已重置（15 分钟）");
    } catch (err) {
      toast(err.message, "err");
    }
  };

  $("btnGpuGuardStop").onclick = () => $("btnStopSession").click();

  window.addEventListener("beforeunload", (e) => {
    const running = !!(state.activeJob && state.activeJob.status === "running");
    const gpuOnline = !!(state.status?.session_active || state.status?.gpu_active);
    if (running || gpuOnline) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  $("btnCancelJob").onclick = async () => {
    const btn = $("btnCancelJob");
    btn.disabled = true;
    try {
      await api("/api/jobs/cancel", { method: "POST" });
      toast("已请求终止任务");
    } catch (err) {
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
    }
  };

  $("btnClearLogs").onclick = () => { $("logStream").innerHTML = ""; };
  $("btnRefreshBatches").onclick = () => refreshBatches(false);
  if ($("btnOpenDriveMusic")) {
    $("btnOpenDriveMusic").onclick = () => {
      openDriveFolderInNewTab({ kind: "music", create_if_missing: true }, "");
    };
  }
  if ($("btnCreateDriveBatchUpload")) {
    $("btnCreateDriveBatchUpload").onclick = async () => {
      const rawBatch = $("newDriveBatchName")?.value || "";
      const cleanBatch = rawBatch.replace(/^\/+|\/+$/g, "");
      if (!cleanBatch.trim()) return toast("请输入新建云盘批次名", "err");
      const res = await openDriveFolderInNewTab(
        { kind: "music_batch", batch_name: cleanBatch, create_if_missing: true },
        cleanBatch
      );
      if (res?.navigated && $("newDriveBatchName")) $("newDriveBatchName").value = "";
    };
  }
  if ($("btnArchiveLooseMusic")) {
    $("btnArchiveLooseMusic").onclick = archiveLooseMusic;
  }
  if ($("btnOpenNestedBatchDrive")) {
    $("btnOpenNestedBatchDrive").onclick = () => {
      if (!state.activeBatch) return;
      openDriveFolderInNewTab({ kind: "music_batch", batch_name: state.activeBatch, create_if_missing: false }, state.activeBatch);
    };
  }
  if ($("btnExternalUploadRefreshNow")) {
    $("btnExternalUploadRefreshNow").onclick = refreshAfterExternalDriveUpload;
  }
  if ($("btnDismissExternalHint")) {
    $("btnDismissExternalHint").onclick = () => {
      state.pendingExternalDriveRefresh = { armed: false, leftPage: false, targetBatch: "" };
      if ($("externalUploadReturnHint")) $("externalUploadReturnHint").classList.add("hidden");
    };
  }
  if ($("btnImportDriveFolder")) {
    $("btnImportDriveFolder").onclick = importDriveFolder;
  }
  if ($("btnOpenDryDrive")) {
    $("btnOpenDryDrive").addEventListener("click", (e) => {
      if (state.status?.gdrive?.connected && state.activeBatch) {
        if (typeof e?.preventDefault === "function") e.preventDefault();
        openDriveFolderInNewTab({ kind: "dereverb_batch", batch_name: state.activeBatch, create_if_missing: false });
      }
    });
  }
  if ($("btnOpenOutputDrive")) {
    $("btnOpenOutputDrive").addEventListener("click", (e) => {
      if (state.status?.gdrive?.connected && state.activeBatch) {
        if (typeof e?.preventDefault === "function") e.preventDefault();
        openDriveFolderInNewTab({ kind: "output_batch", batch_name: state.activeBatch, create_if_missing: false });
      }
    });
  }
  $("btnMismatchDriveAuth").onclick = () => $("btnDriveAuth").click();
  $("btnMismatchColabLogin").onclick = () => $("btnLogin").click();
  $("btnUseActiveBatch").onclick = () => {
    if (!state.activeBatch) return toast("请先在上方选中一个批次", "err");
    $("uploadBatchName").value = state.activeBatch;
    toast(`已填入当前批次「${state.activeBatch}」`);
  };
  $("btnUploadSongs").onclick = uploadSongs;
  $("btnRunUvr").onclick = runUvr;
  $("btnSaveGrouping").onclick = saveGenderGrouping;
  $("btnLoadApplioModels").onclick = () => loadApplioModels(false, true);
  $("btnInspectHf").onclick = () => inspectHfRepo($("hfRepoUrl")?.value || "", "advanced", true, false);
  if ($("chkHfQuickDownload")) {
    $("chkHfQuickDownload").addEventListener("change", (e) => {
      const checked = !!e.target.checked;
      syncHfQuickUI();
      if (!checked) return;
      if (!state.config) return;
      const targetRepo = getSelectedHfQuickRepo();
      if (!targetRepo) {
        toast("请先点击右上角【管理仓库】添加 Hugging Face 模型仓库", "err");
        return;
      }
      if (!hfInspectMatchesQuickRepo()) {
        inspectHfRepo(targetRepo, "quick", false, true);
      }
    });
  }
  if ($("hfQuickRepoSelect")) {
    $("hfQuickRepoSelect").addEventListener("change", (e) => {
      const nextRepo = (e.target.value || "").trim();
      state.selectedHfQuickRepo = nextRepo;
      syncHfQuickRepoLabel();
      if ($("chkHfQuickDownload")?.checked && nextRepo) {
        if (state.hfInspectLoading || !hfInspectMatchesQuickRepo()) {
          inspectHfRepo(nextRepo, "quick", false, true);
          return;
        }
      } else if (
        state.hfInspectLoading
        && state.hfInspectSource === "quick"
        && normalizeHfRepoIdentity(state.hfInspectTargetUrl) !== normalizeHfRepoIdentity(nextRepo)
      ) {
        invalidateHfInspect();
      }
      syncHfQuickUI();
      updateHfImportBtnState();
    });
  }
  if ($("hfQuickModelSelect")) {
    $("hfQuickModelSelect").addEventListener("change", (e) => {
      const val = e.target.value;
      if (val === "__custom__" || !hfInspectMatchesQuickRepo()) return;
      const allFiles = state.hfInspect.files || [];
      for (const f of allFiles) {
        if (f.ext === ".pth" || f.ext === ".zip" || f.ext === ".index") {
          state.hfSelectedFiles.delete(f.path);
        }
      }
      if (val) {
        const picked = allFiles.find((f) => f.path === val);
        state.hfSelectedFiles.add(val);
        if (picked) {
          const matchedIdx = findMatchingHfIndex(
            picked,
            allFiles,
            state.hfInspect.recommended_index,
            state.hfInspect.recommended_pth || ""
          );
          if (matchedIdx) state.hfSelectedFiles.add(matchedIdx.path);
          if ($("hfTargetFolder")) {
            $("hfTargetFolder").value = suggestFolderForHfFile(picked, state.hfInspect);
          }
        }
      }
      renderHfFileList();
    });
  }
  if ($("btnHfQuickRefresh")) {
    $("btnHfQuickRefresh").onclick = () => {
      const targetRepo = getSelectedHfQuickRepo();
      if (!targetRepo) {
        syncHfQuickUI();
        return toast("请先点击右上角【管理仓库】添加 Hugging Face 模型仓库", "err");
      }
      return inspectHfRepo(targetRepo, "quick", true, false);
    };
  }
  if ($("btnHfQuickImport")) $("btnHfQuickImport").onclick = () => importHfModels(true);
  if ($("btnHfQuickOpenSettings")) {
    $("btnHfQuickOpenSettings").onclick = () => openSettingsModal("cfgHfRepoNewUrl");
  }
  if ($("btnHfQuickMore")) {
    $("btnHfQuickMore").onclick = () => {
      const details = $("modelImportDetails");
      if (details) {
        details.open = !details.open;
        if (details.open && $("hfRepoUrl")) $("hfRepoUrl").focus();
      }
    };
  }
  if ($("hfTargetFolder")) {
    $("hfTargetFolder").addEventListener("input", () => syncHfQuickUI());
  }
  $("hfRepoUrl").addEventListener("input", () => {
    const cur = $("hfRepoUrl").value.trim();
    const inspectedUrl = (state.hfInspect?.input_url || "").trim();
    const quickInFlight = state.hfInspectLoading && (
      state.hfInspectSource === "quick"
      || (
        state.hfInspectSource !== "advanced"
        && state.hfInspectTargetUrl
        && (
          normalizeHfRepoIdentity(state.hfInspectTargetUrl) === normalizeHfRepoIdentity(getSelectedHfQuickRepo())
          || normalizeHfRepoIdentity(state.hfInspectTargetUrl) === normalizeHfRepoIdentity(getConfiguredHfRepo())
        )
        && cur !== state.hfInspectTargetUrl
      )
    );
    if (quickInFlight) return;
    if (state.hfInspectLoading || (state.hfInspect && cur !== inspectedUrl)) {
      invalidateHfInspect();
      syncHfQuickUI();
      updateHfImportBtnState();
    }
  });
  $("hfRepoUrl").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      inspectHfRepo($("hfRepoUrl")?.value || "", "advanced", true, false);
    }
  });
  $("hfFolderFilter").addEventListener("change", (e) => {
    state.hfFolderFilter = e.target.value;
    renderHfFileList();
  });
  $("hfPthSelect").addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "__custom__" || !state.hfInspect) return;
    for (const f of state.hfInspect.files || []) {
      if (f.ext === ".pth" || f.ext === ".zip") state.hfSelectedFiles.delete(f.path);
    }
    if (val) state.hfSelectedFiles.add(val);
    renderHfFileList();
  });
  $("hfIndexSelect").addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "__custom__" || !state.hfInspect) return;
    for (const f of state.hfInspect.files || []) {
      if (f.ext === ".index") state.hfSelectedFiles.delete(f.path);
    }
    if (val) state.hfSelectedFiles.add(val);
    renderHfFileList();
  });
  $("btnHfPickRecommended").onclick = () => {
    if (!state.hfInspect) return;
    state.hfSelectedFiles = new Set(state.hfInspect.recommended_files || []);
    renderHfFileList();
  };
  $("btnHfSelectAll").onclick = () => {
    if (!state.hfInspect) return;
    const vis = getVisibleHfFiles();
    const nonTrain = vis.filter((f) => !f.is_training_weight);
    const pool = nonTrain.length ? nonTrain : vis;
    for (const f of pool) state.hfSelectedFiles.add(f.path);
    renderHfFileList();
  };
  $("btnHfClearAll").onclick = () => {
    state.hfSelectedFiles.clear();
    renderHfFileList();
  };
  $("btnImportHf").onclick = () => importHfModels(false);
  $("btnUploadModel").onclick = uploadModelFiles;
  $("btnRunApplio").onclick = runApplio;
  $("btnRefreshOutputs").onclick = () => loadOutputs(false);
  $("btnDownloadOutputs").onclick = downloadOutputs;
  $("btnPickDownloadDir").onclick = () => pickLocalFolder("downloadDirInput");
  $("btnPickCfgDownloadDir").onclick = () => pickLocalFolder("cfgDownloadDir");

  $("btnAllFemale").onclick = () => {
    notifyUserActivity();
    for (const f of state.dryVocals) state.genderAssignments[dryKey(f)] = "female";
    renderDryVocals();
  };
  $("btnAllMale").onclick = () => {
    notifyUserActivity();
    for (const f of state.dryVocals) state.genderAssignments[dryKey(f)] = "male";
    renderDryVocals();
  };
  $("chkApplioAutoStop").addEventListener("change", () => {
    notifyUserActivity();
    saveApplioAutoStopConfig().catch((err) => toast(err.message, "err"));
  });

  for (const g of ["female", "male"]) {
    $(`${g}Enabled`).addEventListener("change", (e) => {
      notifyUserActivity();
      $(`${g}Card`).classList.toggle("dimmed", !e.target.checked);
    });
    $(`${g}Model`).addEventListener("change", () => {
      notifyUserActivity();
      updateModelIndexHint(g);
    });
    $(`${g}Preset`).addEventListener("change", (e) => {
      notifyUserActivity();
      applyPresetToGroup(g, e.target.value);
    });
    $(`${g}FormantPreset`).addEventListener("change", (e) => {
      notifyUserActivity();
      applyFormantToGroup(g, e.target.value);
    });
    $(`${g}Pitch`).addEventListener("input", () => notifyUserActivity());
    $(`${g}F0`).addEventListener("change", () => notifyUserActivity());
    $(`${g}IndexRate`).addEventListener("input", () => notifyUserActivity());
    $(`${g}RmsRate`).addEventListener("input", () => notifyUserActivity());
    $(`${g}Protect`).addEventListener("input", () => notifyUserActivity());
    const markCustomFormant = () => {
      notifyUserActivity();
      if ($(`${g}FormantPreset`).value !== "custom") {
        $(`${g}FormantPreset`).value = "custom";
      }
    };
    $(`${g}Qfrency`).addEventListener("input", markCustomFormant);
    $(`${g}Timbre`).addEventListener("input", markCustomFormant);
  }
  document.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      notifyUserActivity();
      $(btn.dataset.target).value = btn.dataset.val;
    });
  });

  const closeModal = () => closeSettingsModal();
  if ($("btnAutoDetectCfgHfRepoName")) {
    $("btnAutoDetectCfgHfRepoName").onclick = async () => {
      const urlEl = $("cfgHfRepoNewUrl");
      const nameEl = $("cfgHfRepoNewName");
      const targetUrl = (urlEl?.value || "").trim();
      const startName = nameEl ? nameEl.value : "";
      const detected = await detectHfRepoName(targetUrl, $("btnAutoDetectCfgHfRepoName"));
      if (detected === null || !detected) return;
      if (urlEl && urlEl.value.trim() !== targetUrl) return;
      if (nameEl && nameEl.value !== startName) return;
      if (nameEl) nameEl.value = detected;
      toast(`已识别备注名：${detected}`);
    };
  }
  if ($("btnAddCfgHfRepo")) {
    $("btnAddCfgHfRepo").onclick = () => {
      addHfRepoToDraft(
        $("cfgHfRepoNewName")?.value || "",
        $("cfgHfRepoNewUrl")?.value || ""
      );
    };
  }
  for (const inputId of ["cfgHfRepoNewName", "cfgHfRepoNewUrl"]) {
    if ($(inputId)) {
      $(inputId).addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          addHfRepoToDraft(
            $("cfgHfRepoNewName")?.value || "",
            $("cfgHfRepoNewUrl")?.value || ""
          );
        }
      });
    }
  }
  $("btnToggleTheme").onclick = () => {
    const root = document.documentElement;
    const cur = root.getAttribute("data-theme") === "dark" ? "dark" : "light";
    const next = cur === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("ai-cover-theme", next); } catch (_) {}
    toast(next === "dark" ? "已切换至暗色录音室主题" : "已切换至清爽浅色主题");
  };
  $("btnOpenSettings").onclick = () => openSettingsModal();
  if ($("btnReauthFromSettings")) {
    $("btnReauthFromSettings").onclick = () => {
      const curId = ($("cfgClientId")?.value || "").trim();
      const curSec = ($("cfgClientSecret")?.value || "").trim();
      const savedId = (state.config?.rclone_client_id || "").trim();
      if (curId !== savedId || curSec !== "") {
        const msg = "检测到凭据输入框有未保存修改，请先点击底部【保存设置】后再重新授权。";
        setOAuthJsonMsg(msg, "warn");
        toast(msg, "err");
        return;
      }
      closeSettingsModal();
      $("btnDriveAuth").click();
    };
  }
  if ($("btnClearOAuthCreds")) {
    $("btnClearOAuthCreds").onclick = () => {
      state.oauthJsonReadSeq += 1;
      if ($("cfgClientId")) $("cfgClientId").value = "";
      if ($("cfgClientSecret")) {
        $("cfgClientSecret").value = "";
        $("cfgClientSecret").placeholder = "可选";
      }
      if ($("cfgOAuthJsonFile")) $("cfgOAuthJsonFile").value = "";
      setOAuthJsonMsg("已清空凭据输入框，点击【保存设置】并重新【云盘授权】后将切回默认公共通道。", "ok");
    };
  }
  if ($("btnImportOAuthJson")) {
    $("btnImportOAuthJson").onclick = () => {
      if ($("cfgOAuthJsonFile") && typeof $("cfgOAuthJsonFile").click === "function") {
        $("cfgOAuthJsonFile").click();
      }
    };
  }
  if ($("cfgOAuthJsonFile")) {
    $("cfgOAuthJsonFile").addEventListener("change", async (e) => {
      const targetEl = e?.target || $("cfgOAuthJsonFile");
      const file = targetEl?.files?.[0];
      if (!file) return;
      const readSeq = ++state.oauthJsonReadSeq;
      const isStale = () => (
        readSeq !== state.oauthJsonReadSeq
        || ($("settingsModal") && $("settingsModal").classList.contains("hidden"))
      );
      try {
        const text = typeof file.text === "function" ? await file.text() : "";
        if (isStale()) return;
        const parsed = parseGoogleOAuthClientJson(text);
        if (isStale()) return;
        if (!parsed.ok) {
          setOAuthJsonMsg(parsed.message, "err");
          return;
        }
        if ($("cfgClientId")) $("cfgClientId").value = parsed.client_id;
        if ($("cfgClientSecret")) $("cfgClientSecret").value = parsed.client_secret;
        setOAuthJsonMsg(parsed.message, "ok");
      } catch (err) {
        if (isStale()) return;
        setOAuthJsonMsg(`读取 JSON 文件失败：${err?.message || err}`, "err");
      } finally {
        if (!isStale() && targetEl) targetEl.value = "";
      }
    });
  }
  if ($("cfgClientId")) {
    $("cfgClientId").addEventListener("input", validateOAuthInputSoftHint);
  }
  if ($("cfgClientSecret")) {
    $("cfgClientSecret").addEventListener("input", validateOAuthInputSoftHint);
  }
  $("btnCloseSettings").onclick = closeModal;
  $("btnCancelSettings").onclick = closeModal;
  $("settingsModal").addEventListener("click", (e) => {
    if (e.target === $("settingsModal")) closeModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("settingsModal").classList.contains("hidden")) closeModal();
  });
  $("btnLogoutAccount").onclick = async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
      state.autoLoadedOnce = false;
      state.lastColabEmail = "";
      clearColabQuotaState();
      renderQuotaPills();
      toast("已退出账号");
      closeModal();
      refreshStatus();
    } catch (err) {
      toast(err.message, "err");
    }
  };
  $("btnSaveSettings").onclick = async () => {
    if (!state.config) return toast("配置尚未加载完成，请稍候", "err");
    if (!commitActiveSettingsHfEdit()) return;
    const pendingUrl = ($("cfgHfRepoNewUrl")?.value || "").trim();
    if (pendingUrl) {
      const added = addHfRepoToDraft($("cfgHfRepoNewName")?.value || "", pendingUrl);
      if (!added) return;
    }
    const cfg = applyUvrInputsToConfig(structuredClone(state.config));
    cfg.proxy_url = $("cfgProxy").value.trim();
    cfg.gpu_type = $("cfgGpu").value;
    cfg.download_dir = $("cfgDownloadDir").value.trim();
    cfg.folders.music_dir = $("cfgMusicDir").value.trim();
    cfg.folders.vocal_sep_dir = $("cfgVocalDir").value.trim();
    cfg.folders.deharmony_dir = $("cfgDeharmDir").value.trim();
    cfg.folders.dereverb_dir = $("cfgDerevDir").value.trim();
    cfg.folders.output_dir = $("cfgOutDir").value.trim();
    cfg.folders.applio_backup_dir = $("cfgApplioDir").value.trim();
    cfg.hf_model_repos = state.settingsHfReposDraft.map((it) => ({
      name: (it.name || "").trim(),
      url: (it.url || "").trim(),
    }));
    if (!cfg.hf_model_repos.length) {
      cfg.hf_model_repo = "";
    } else {
      const defNorm = normalizeHfRepoIdentity(state.settingsHfDefaultUrl);
      const matchedDef = cfg.hf_model_repos.find(
        (it) => it.url === state.settingsHfDefaultUrl || (defNorm && normalizeHfRepoIdentity(it.url) === defNorm)
      );
      cfg.hf_model_repo = matchedDef ? matchedDef.url : cfg.hf_model_repos[0].url;
    }
    const emptyFolder = Object.entries(cfg.folders).find(([, v]) => !String(v || "").replace(/^\/+|\/+$/g, "").trim());
    if (emptyFolder) {
      return toast("Google Drive 各阶段目录名不能为空，请填写完整后再保存。", "err");
    }
    cfg.rclone_client_id = $("cfgClientId").value.trim();
    cfg.rclone_client_secret = $("cfgClientSecret").value.trim();
    try {
      const res = await api("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      });
      state.config = res.config;
      state.hasRcloneClientSecret = Boolean(res.has_rclone_client_secret);
      syncConfigToUI(false);
      closeModal();
      if (res.reauth_required) {
        toast("设置已保存；请重新点击【云盘授权】使新凭据生效");
        if (confirm("自定义 Google Drive Client ID / Secret 已变更，现有云盘令牌仍绑定旧凭据。\n\n是否立即重新打开【云盘授权】使其生效？")) {
          $("btnDriveAuth").click();
        }
      } else {
        toast("设置已保存");
      }
      await refreshStatus();
      if (state.status?.logged_in && !state.status?.checking) {
        refreshColabQuota(true);
      }
    } catch (err) {
      toast(err.message, "err");
    }
  };
}

async function init() {
  bindEvents();
  connectSSE();
  try {
    const [cfgData, logData] = await Promise.all([
      api("/api/config"),
      api("/api/logs/recent?limit=200"),
    ]);
    state.config = cfgData.config;
    state.hasRcloneClientSecret = Boolean(cfgData.has_rclone_client_secret);
    state.applioPresets = cfgData.applio_presets || {};
    state.formantPresets = cfgData.formant_presets || {};
    state.uvrChoices = cfgData.uvr_model_choices || {};
    syncConfigToUI(true);
    for (const entry of logData.logs || []) appendLog(entry, true);
    await refreshStatus();
  } catch (err) {
    toast(err.message, "err");
  }
}

init();
