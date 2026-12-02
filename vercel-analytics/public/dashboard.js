(() => {
  const $ = (selector) => document.querySelector(selector);
  const state = {
    token: sessionStorage.getItem("futurex-analytics-token") || "",
    demo: false,
    analytics: null,
    questions: [],
    reports: [],
    page: 1,
    pages: 1,
    total: 0,
    activityChart: null,
    topicChart: null,
    currentQuestion: null,
  };
  const colors = ["#8978ed", "#40b995", "#64a1e8", "#efae58", "#df7da2", "#42b8c5", "#9d86d8"];
  const sampleQuestions = [
    { question: "How do I register for Grade 9?", topic: "Registration", answer: "Choose your grade from the registration screen." },
    { question: "How can I sign up for grade nine?", topic: "Registration", answer: "Choose your grade from the registration screen." },
    { question: "How much is the Grade 9 course fee?", topic: "Pricing", answer: "Check the current pricing section in the app." },
    { question: "What is the price for grade 9 classes?", topic: "Pricing", answer: "Current course prices are listed in the app." },
    { question: "I forgot my password, how can I log in?", topic: "Account access", answer: "Use Forgot password on the login screen." },
    { question: "The video lesson will not load", topic: "Technical support", answer: null },
    { question: "When is the next exam practice?", topic: "Exams", answer: "Practice tests are available in the exam section." },
    { question: "Can I download lessons for offline use?", topic: "App features", answer: null },
    { question: "How can I change my registered phone number?", topic: "Account access", answer: "Contact support to update the registered number." },
    { question: "I paid but my course is still locked", topic: "Payments", answer: null },
    { question: "Do you have Grade 10 biology lessons?", topic: "Courses", answer: "Browse the Grade 10 course catalog in the app." },
    { question: "Where can I see my test results?", topic: "Exams", answer: "Results appear in your exam history." },
  ];
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
  const fmt = (value) => Number(value || 0).toLocaleString();
  function selectedRange() {
    if ($("#period-select").value !== "custom") return { days: Number($("#period-select").value || 7) };
    const from = $("#date-from").value;
    const to = $("#date-to").value;
    if (!from || !to) return null;
    const start = new Date(`${from}T00:00:00Z`);
    const end = new Date(`${to}T00:00:00Z`);
    const days = Math.floor((end.valueOf() - start.valueOf()) / 86_400_000) + 1;
    if (!Number.isFinite(days) || days < 1 || days > 366) throw new Error("Choose a valid date range of up to 366 days.");
    return { from, to, days };
  }
  const period = () => {
    try { return selectedRange()?.days || 7; } catch { return 7; }
  };
  function rangeParams() {
    const range = selectedRange();
    if (!range) throw new Error("Choose both a start and end date for the custom range.");
    return range.from
      ? new URLSearchParams({ from: range.from, to: range.to })
      : new URLSearchParams({ period: String(range.days) });
  }
  const theme = localStorage.getItem("futurex-analytics-theme");

  if (theme === "dark") document.body.classList.add("dark");

  function showBanner(message, error = false) {
    const element = error ? $("#error-banner") : $("#setup-banner");
    element.textContent = message;
    element.classList.remove("hidden");
  }
  function clearError() { $("#error-banner").classList.add("hidden"); }
  function tokenHeaders() {
    return state.token ? { Authorization: `Bearer ${state.token}` } : {};
  }
  async function request(url, options = {}) {
    const response = await fetch(url, {
      ...options,
      headers: { ...tokenHeaders(), ...(options.headers || {}) },
    });
    if (!response.ok) {
      const body = await response.text();
      let message = "";
      try {
        const payload = JSON.parse(body);
        if (typeof payload?.error === "string") message = payload.error;
      } catch {
        const contentType = response.headers.get("content-type") || "";
        if (!contentType.includes("text/html")) {
          message = body.replace(/\s+/g, " ").trim().slice(0, 240);
        }
      }
      const error = new Error(message || `Request failed (${response.status})`);
      error.status = response.status;
      throw error;
    }
    return response;
  }
  function needsLogin() {
    $("#auth-error").textContent = "";
    $("#auth-token").value = "";
    if (!$("#auth-dialog").open) $("#auth-dialog").showModal();
  }
  function setDemoMode() {
    state.demo = true;
    showBanner("Demo preview — DATABASE_URL is not configured. Add the Neon connection string to the deployment environment, run the schema and seed scripts, then reload to view live student activity.");
  }
  function dayText(offset) {
    const date = new Date();
    date.setUTCDate(date.getUTCDate() - offset);
    return date.toISOString().slice(0, 10);
  }
  function normalize(value) {
    const synonyms = { cost: "price", costs: "price", amount: "price", fee: "price", fees: "price", tuition: "price",
      enroll: "registration", enrollment: "registration", register: "registration", "sign": "sign", signup: "registration",
      password: "login", signin: "login", "sign-in": "login", test: "exam", tests: "exam", subject: "course", subjects: "course" };
    const numbers = { one: "1", two: "2", three: "3", four: "4", five: "5", six: "6", seven: "7", eight: "8", nine: "9", ten: "10" };
    return value.toLowerCase().replace(/\b(sign up|sign-up|create account|enroll in)\b/g, "registration")
      .replace(/\b(one|two|three|four|five|six|seven|eight|nine|ten)\b/g, (word) => numbers[word])
      .replace(/[^\p{L}\p{N}]+/gu, " ").trim().split(/\s+/)
      .filter((word) => word && !["a", "an", "and", "can", "do", "for", "how", "i", "in", "is", "it", "my", "of", "the", "to", "what", "where"].includes(word))
      .map((word) => synonyms[word] || word.replace(/s$/, "")).sort().join(" ");
  }
  function makeDemoData(days, customFrom, customTo) {
    const records = [];
    for (let ago = 0; ago < Math.max(days, 30); ago += 1) {
      const count = 9 + ((ago * 7 + 3) % 13);
      for (let index = 0; index < count; index += 1) {
        const sample = sampleQuestions[(ago * 3 + index * 5) % sampleQuestions.length];
        const hour = 7 + ((index * 5 + ago) % 15);
        const date = new Date(`${dayText(ago)}T${String(hour).padStart(2, "0")}:${String(index * 11 % 60).padStart(2, "0")}:00Z`);
        const isAnswered = Boolean(sample.answer) && (index + ago) % 7 !== 0;
        records.push({
          id: ago * 30 + index + 1,
          student_id: `student-${String((index * 11 + ago * 3) % 34 + 1).padStart(3, "0")}`,
          question_text: sample.question,
          topic_category: sample.topic,
          ai_answer_summary: sample.answer,
          is_answered: isAnswered,
          is_flagged: !sample.answer,
          created_at: date.toISOString(),
          question_group: `${sample.topic}:${normalize(sample.question)}`,
        });
      }
    }
    const begin = new Date(`${customFrom || dayText(days - 1)}T00:00:00Z`);
    const end = new Date(`${customTo || dayText(0)}T23:59:59.999Z`);
    const visible = records.filter((row) => new Date(row.created_at) >= begin && new Date(row.created_at) <= end);
    const previousStart = new Date(begin);
    previousStart.setUTCDate(previousStart.getUTCDate() - days);
    const previousCount = records.filter((row) => new Date(row.created_at) >= previousStart && new Date(row.created_at) < begin).length;
    const daily = Array.from({ length: days }, (_, offset) => {
      const currentDay = new Date(begin);
      currentDay.setUTCDate(currentDay.getUTCDate() + offset);
      const date = currentDay.toISOString().slice(0, 10);
      const rows = visible.filter((row) => row.created_at.slice(0, 10) === date);
      return { date, questions: rows.length, students: new Set(rows.map((row) => row.student_id)).size };
    });
    const grouped = new Map();
    visible.forEach((row) => {
      const entry = grouped.get(row.question_group) || { question_group: row.question_group, representative_question: row.question_text, similar_phrasings: [], ask_count: 0, category: row.topic_category };
      entry.ask_count += 1;
      if (!entry.similar_phrasings.includes(row.question_text)) entry.similar_phrasings.push(row.question_text);
      grouped.set(row.question_group, entry);
    });
    const leaderboard = [...grouped.values()].sort((a, b) => b.ask_count - a.ask_count).slice(0, 8).map((row) => ({
      ...row, previous_count: Math.max(0, row.ask_count - 1), volume_percent: Math.round(row.ask_count / Math.max(1, visible.length) * 1000) / 10, change: 1,
    }));
    const topicMap = new Map();
    visible.forEach((row) => topicMap.set(row.topic_category, (topicMap.get(row.topic_category) || 0) + 1));
    const topics = [...topicMap].map(([category, count]) => ({ category, count })).sort((a, b) => b.count - a.count);
    const heat = new Map();
    visible.forEach((row) => {
      const date = new Date(row.created_at);
      const key = `${date.getUTCDay() || 7}:${date.getUTCHours()}`;
      heat.set(key, (heat.get(key) || 0) + 1);
    });
    return {
      range: { from: daily[0]?.date, to: daily.at(-1)?.date, days },
      kpis: {
        totalQuestions: visible.length,
        activeStudentsToday: new Set(visible.filter((row) => row.created_at.slice(0, 10) === dayText(0)).map((row) => row.student_id)).size,
        uniqueStudents: new Set(visible.map((row) => row.student_id)).size,
        weeklyQuestions: records.filter((row) => new Date(row.created_at) >= new Date(`${dayText(6)}T00:00:00Z`)).length,
        weeklyUniqueStudents: new Set(records.filter((row) => new Date(row.created_at) >= new Date(`${dayText(6)}T00:00:00Z`)).map((row) => row.student_id)).size,
        growthPercent: previousCount ? Math.round((visible.length - previousCount) / previousCount * 1000) / 10 : 0,
        topQuestion: leaderboard[0]?.representative_question || null,
        topTopic: topics[0]?.category || null,
      },
      activity: daily,
      leaderboard,
      topics,
      heatmap: [...heat].map(([key, count]) => {
        const [day_of_week, hour_of_day] = key.split(":").map(Number);
        return { day_of_week, hour_of_day, count };
      }),
      openQuestions: records.filter((row) => !row.is_answered || row.is_flagged).slice(0, 8),
      allQuestions: visible.sort((a, b) => b.created_at.localeCompare(a.created_at)),
    };
  }
  function renderKpis(data) {
    const kpi = data.kpis;
    $("#kpi-questions").textContent = fmt(kpi.totalQuestions);
    $("#kpi-today").textContent = fmt(kpi.activeStudentsToday);
    $("#kpi-students").textContent = fmt(kpi.weeklyUniqueStudents);
    $("#kpi-weekly-questions").textContent = `${fmt(kpi.weeklyQuestions)} questions in the last 7 days`;
    $("#kpi-topic").textContent = kpi.topTopic || "No questions yet";
    $("#kpi-top-question").textContent = kpi.topQuestion || "No question data yet";
    const growth = Number(kpi.growthPercent || 0);
    const pill = $("#kpi-growth");
    pill.textContent = `${growth > 0 ? "+" : ""}${growth}%`;
    pill.classList.toggle("negative", growth < 0);
  }
  function renderCharts(data) {
    const activityEmpty = $("#activity-empty");
    const topicEmpty = $("#topic-empty");
    if (window.Chart && data.activity.length) {
      activityEmpty.classList.add("hidden");
      if (state.activityChart) state.activityChart.destroy();
      state.activityChart = new Chart($("#activity-chart"), {
        data: {
          labels: data.activity.map((item) => new Date(`${item.date}T00:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" })),
          datasets: [
            { type: "bar", label: "Questions", data: data.activity.map((item) => item.questions), backgroundColor: "#9484ef", borderRadius: 4, maxBarThickness: 22, yAxisID: "y" },
            { type: "line", label: "Unique students", data: data.activity.map((item) => item.students), borderColor: "#35b78e", backgroundColor: "#35b78e", pointRadius: 2, pointHoverRadius: 4, tension: .35, yAxisID: "y1" },
          ],
        },
        options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false }, plugins: { legend: { display: false } },
          scales: { x: { grid: { display: false }, ticks: { color: "#999cac", font: { size: 9 }, maxRotation: 0 } },
            y: { beginAtZero: true, grid: { color: "rgba(130,130,150,.10)" }, ticks: { color: "#999cac", precision: 0, font: { size: 9 } } },
            y1: { beginAtZero: true, position: "right", grid: { display: false }, ticks: { color: "#999cac", precision: 0, font: { size: 9 } } } } },
      });
    } else {
      activityEmpty.classList.remove("hidden");
    }
    const topics = data.topics.slice(0, 7);
    if (window.Chart && topics.length) {
      topicEmpty.classList.add("hidden");
      if (state.topicChart) state.topicChart.destroy();
      state.topicChart = new Chart($("#topic-chart"), {
        type: "doughnut",
        data: { labels: topics.map((item) => item.category), datasets: [{ data: topics.map((item) => item.count), backgroundColor: colors, borderWidth: 3, borderColor: getComputedStyle(document.body).getPropertyValue("--surface"), hoverOffset: 4 }] },
        options: { maintainAspectRatio: false, cutout: "68%", plugins: { legend: { display: false } } },
      });
      $("#topic-legend").innerHTML = topics.slice(0, 6).map((item, index) => `<div class="topic-item"><i class="topic-color" style="background:${colors[index]}"></i><span>${esc(item.category)}</span><b>${fmt(item.count)}</b></div>`).join("");
    } else {
      topicEmpty.classList.remove("hidden");
      $("#topic-legend").innerHTML = "";
    }
  }
  function renderLeaderboard(rows) {
    const target = $("#leaderboard");
    if (!rows.length) {
      target.innerHTML = '<div class="empty-row">No recurring questions found in this period.</div>';
      return;
    }
    const max = Math.max(...rows.map((row) => Number(row.ask_count)));
    target.innerHTML = rows.map((row, index) => {
      const change = Number(row.change || 0);
      const trend = change > 0 ? "up" : change < 0 ? "down" : "flat";
      const phrases = row.similar_phrasings || [];
      const similar = phrases.length > 1
        ? `<details class="similar-phrases"><summary>See ${phrases.length} similar phrasings</summary><ul>${phrases.map((phrase) => `<li>${esc(phrase)}</li>`).join("")}</ul></details>`
        : "";
      return `<div class="leader-row"><span class="rank-badge rank-${index + 1}">#${index + 1}</span><div><div class="leader-question" title="${esc(row.representative_question)}">${esc(row.representative_question)}</div><div class="leader-category">${esc(row.category || row.question_group?.split(":")[0] || "Question group")}</div></div><div class="progress-track"><div class="progress-fill" style="width:${Math.max(4, Number(row.ask_count) / max * 100)}%"></div></div><div class="ask-count">${fmt(row.ask_count)}<small>${Number(row.volume_percent || 0)}% volume</small></div><div class="trend ${trend}">${change > 0 ? "↑" : change < 0 ? "↓" : "–"} ${Math.abs(change)} <span>vs prior</span></div>${similar}</div>`;
    }).join("");
  }
  function renderHeatmap(rows) {
    const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const counts = new Map(rows.map((row) => [`${row.day_of_week}:${row.hour_of_day}`, Number(row.count)]));
    const peak = Math.max(1, ...counts.values());
    let markup = '<span class="heat-hour"></span>';
    for (let hour = 0; hour < 24; hour += 1) markup += `<span class="heat-hour">${hour % 3 === 0 ? String(hour).padStart(2, "0") : ""}</span>`;
    days.forEach((label, index) => {
      const day = index + 1;
      markup += `<span class="heat-day">${label}</span>`;
      for (let hour = 0; hour < 24; hour += 1) {
        const count = counts.get(`${day}:${hour}`) || 0;
        const level = count ? Math.min(4, Math.ceil(count / peak * 4)) : 0;
        markup += `<span class="heat-cell ${level ? `level-${level}` : ""}" title="${label}, ${String(hour).padStart(2, "0")}:00 UTC · ${count} questions"></span>`;
      }
    });
    $("#heatmap").innerHTML = markup;
  }
  function relativeTime(value) {
    const minutes = Math.max(0, Math.round((Date.now() - new Date(value).valueOf()) / 60_000));
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    return days === 1 ? "Yesterday" : `${days}d ago`;
  }
  function renderOpenQuestions(rows) {
    if (!rows.length) {
      $("#open-questions").innerHTML = '<div class="empty-row">Nothing needs attention right now. Nice work!</div>';
      return;
    }
    $("#open-questions").innerHTML = rows.map((row) => `<article class="open-question" data-question-id="${row.id}" tabindex="0"><div class="open-meta"><span class="topic-badge">${esc(row.topic_category)}</span><span>${relativeTime(row.created_at)}</span></div><p>${esc(row.question_text)}</p><span class="status-badge ${row.is_flagged ? "flagged" : "needs"}">${row.is_flagged ? "Flagged" : "Unanswered"}</span></article>`).join("");
    $("#open-questions").querySelectorAll("[data-question-id]").forEach((item) => {
      item.addEventListener("click", () => openQuestion(item.dataset.questionId));
    });
  }
  function renderQuestionRows(rows) {
    state.questions = rows;
    if (!rows.length) {
      $("#question-rows").innerHTML = '<tr><td class="empty-row" colspan="6">No questions match those filters.</td></tr>';
      return;
    }
    $("#question-rows").innerHTML = rows.map((row) => `<tr data-question-id="${row.id}" tabindex="0"><td title="${esc(row.question_text)}">${esc(row.question_text)}</td><td><span class="topic-badge">${esc(row.topic_category)}</span></td><td><span class="student-id">${esc(row.student_id ? `${row.student_id.slice(0, 12)}…` : "Anonymous")}</span></td><td><span class="status-badge ${row.is_flagged ? "flagged" : row.is_answered ? "" : "needs"}">${row.is_flagged ? "Flagged" : row.is_answered ? "Answered" : "Unanswered"}</span></td><td>${relativeTime(row.created_at)}</td><td class="row-arrow">↗</td></tr>`).join("");
    $("#question-rows").querySelectorAll("[data-question-id]").forEach((item) => {
      item.addEventListener("click", () => openQuestion(item.dataset.questionId));
      item.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") openQuestion(item.dataset.questionId);
      });
    });
  }
  function renderCategories(topics) {
    const selected = $("#category-filter").value;
    $("#category-filter").innerHTML = '<option value="">All topics</option>' + topics.map((item) => `<option value="${esc(item.category)}">${esc(item.category)}</option>`).join("");
    if (topics.some((item) => item.category === selected)) $("#category-filter").value = selected;
  }
  function currentReportMarkup(report) {
    if (!report) return '<div class="report-empty"><span>✦</span><strong>Your weekly brief will appear here</strong><p>Generate a report to turn student questions into practical next steps.</p></div>';
    const insights = typeof report.insights_and_recommendations === "string"
      ? JSON.parse(report.insights_and_recommendations) : report.insights_and_recommendations || {};
    const list = (items) => Array.isArray(items) && items.length
      ? `<ul>${items.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>` : '<p>No observations available for this section.</p>';
    const start = new Date(`${report.week_start.slice(0, 10)}T00:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });
    const end = new Date(`${report.week_end.slice(0, 10)}T00:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
    return `<div class="report-period">${start} – ${end} <span> · ${fmt(report.total_questions)} questions · ${fmt(report.unique_students)} students</span></div>
      <div class="report-grid"><article class="report-block"><h3>Executive summary</h3><p>${esc(report.ai_summary)}</p></article>
      <article class="report-block"><h3>Recurring student struggles</h3>${list(insights.top_struggles)}</article>
      <article class="report-block"><h3>Activity patterns</h3>${list(insights.activity_patterns)}</article>
      <article class="report-block"><h3>Recommended next steps</h3>${list(insights.recommendations)}</article></div>`;
  }
  function renderReports(reports) {
    state.reports = reports;
    const currentValue = $("#report-select").value;
    $("#report-select").innerHTML = '<option value="">Latest report</option>' + reports.map((item) => `<option value="${esc(item.week_start.slice(0, 10))}">Week of ${esc(item.week_start.slice(0, 10))}</option>`).join("");
    if (reports.some((item) => item.week_start.slice(0, 10) === currentValue)) $("#report-select").value = currentValue;
    const selected = state.reports.find((item) => item.week_start.slice(0, 10) === $("#report-select").value) || reports[0];
    $("#report-content").innerHTML = currentReportMarkup(selected);
  }
  function visibleDemoQuestions() {
    const range = selectedRange() || { days: 7 };
    const start = new Date(`${range.from || dayText(range.days - 1)}T00:00:00Z`);
    const end = new Date(`${range.to || dayText(0)}T23:59:59.999Z`);
    const query = $("#question-search").value.trim().toLowerCase();
    const category = $("#category-filter").value;
    return state.analytics.allQuestions.filter((row) =>
      new Date(row.created_at) >= start && new Date(row.created_at) <= end &&
      (!category || row.topic_category === category) &&
      (!$("#unanswered-filter").checked || !row.is_answered || row.is_flagged) &&
      (!query || row.question_text.toLowerCase().includes(query)));
  }
  async function loadQuestions() {
    const range = selectedRange() || { days: 7 };
    if (state.demo) {
      const filtered = visibleDemoQuestions();
      state.total = filtered.length;
      state.pages = Math.max(1, Math.ceil(filtered.length / 10));
      state.page = Math.min(state.page, state.pages);
      renderQuestionRows(filtered.slice((state.page - 1) * 10, state.page * 10));
    } else {
      const params = rangeParams();
      params.set("page", String(state.page));
      params.set("limit", "10");
      if ($("#category-filter").value) params.set("category", $("#category-filter").value);
      if ($("#question-search").value.trim()) params.set("q", $("#question-search").value.trim());
      if ($("#unanswered-filter").checked) params.set("unanswered", "true");
      const payload = await (await request(`/api/questions?${params}`)).json();
      state.total = payload.total;
      state.pages = Math.max(1, payload.pages);
      state.page = payload.page;
      renderQuestionRows(payload.items);
    }
    $("#question-count").textContent = `${fmt(state.total)} question${state.total === 1 ? "" : "s"}`;
    $("#page-label").textContent = `Page ${state.page} of ${state.pages}`;
    $("#prev-page").disabled = state.page <= 1;
    $("#next-page").disabled = state.page >= state.pages;
  }
  async function loadDashboard() {
    clearError();
    $("#question-rows").innerHTML = '<tr><td colspan="6"><div class="table-loading"><span class="spinner"></span> Loading questions…</div></td></tr>';
    let range;
    try { range = selectedRange(); } catch (error) { showBanner(error.message, true); return; }
    if (!range) { showBanner("Choose both dates to display a custom date range."); return; }
    if (state.demo) {
      const data = makeDemoData(range.days, range.from, range.to);
      state.analytics = data;
      renderAll(data);
      return;
    }
    try {
      const payload = await (await request(`/api/analytics?${rangeParams()}`)).json();
      state.analytics = payload;
      renderAll(payload);
      const reportResponse = await request("/api/reports");
      const reports = await reportResponse.json();
      renderReports(reports.reports || []);
    } catch (error) {
      if (error.status === 401) {
        state.token = "";
        sessionStorage.removeItem("futurex-analytics-token");
        needsLogin();
      }
      showBanner(error.message, true);
    }
  }
  function renderAll(data) {
    renderKpis(data);
    renderCharts(data);
    renderLeaderboard(data.leaderboard);
    renderHeatmap(data.heatmap);
    renderOpenQuestions(data.openQuestions);
    renderCategories(data.topics);
    loadQuestions().catch((error) => showBanner(error.message, true));
  }
  async function openQuestion(id) {
    let row = state.questions.find((item) => String(item.id) === String(id));
    if (!row && state.demo) row = state.analytics.allQuestions.find((item) => String(item.id) === String(id));
    if (!row) {
      try {
        const payload = await (await request(`/api/questions/${encodeURIComponent(id)}`)).json();
        row = payload.question;
      } catch (error) { showBanner(error.message, true); return; }
    }
    if (!row) return;
    state.currentQuestion = row;
    $("#drawer-content").innerHTML = `
      <div class="drawer-field"><label>STUDENT QUESTION</label><p>${esc(row.question_text)}</p></div>
      <div class="drawer-field"><label>TOPIC</label><p>${esc(row.topic_category)}</p></div>
      <div class="drawer-field"><label>STUDENT ID</label><p>${esc(row.student_id || "Anonymous")}</p></div>
      <div class="drawer-field"><label>STATUS</label><p>${row.is_flagged ? "Flagged for review" : row.is_answered ? "Answered" : "Unanswered"}</p></div>
      <div class="drawer-field"><label>AI ANSWER SUMMARY</label><p>${esc(row.ai_answer_summary || "No answer summary recorded.")}</p></div>
      <div class="drawer-field"><label>ASKED</label><p>${new Date(row.created_at).toLocaleString()}</p></div>`;
    $("#question-drawer").classList.add("open");
    $("#question-drawer").setAttribute("aria-hidden", "false");
    $("#drawer-overlay").classList.remove("hidden");
  }
  function closeQuestion() {
    $("#question-drawer").classList.remove("open");
    $("#question-drawer").setAttribute("aria-hidden", "true");
    $("#drawer-overlay").classList.add("hidden");
  }
  function downloadCsv() {
    if (state.demo) {
      const rows = visibleDemoQuestions();
      const columns = ["id", "student_id", "question_text", "topic_category", "ai_answer_summary", "is_answered", "is_flagged", "created_at"];
      const cell = (value) => {
        let text = String(value ?? "");
        if (/^[\t\r\n ]*[=+\-@]/.test(text)) text = `'${text}`;
        return `"${text.replace(/"/g, '""')}"`;
      };
      const content = [columns.map(cell).join(","), ...rows.map((row) => columns.map((key) => cell(row[key])).join(","))].join("\r\n");
      saveBlob(new Blob([`\uFEFF${content}`], { type: "text/csv;charset=utf-8" }), "student-questions-demo.csv");
      return;
    }
    const params = rangeParams();
    params.set("format", "csv");
    if ($("#category-filter").value) params.set("category", $("#category-filter").value);
    if ($("#question-search").value.trim()) params.set("q", $("#question-search").value.trim());
    if ($("#unanswered-filter").checked) params.set("unanswered", "true");
    request(`/api/questions?${params}`).then((response) => response.blob())
      .then((blob) => saveBlob(blob, "student-questions.csv"))
      .catch((error) => showBanner(error.message, true));
  }
  function saveBlob(blob, name) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    URL.revokeObjectURL(link.href);
  }
  async function generateReport() {
    clearError();
    const button = $("#generate-report");
    button.disabled = true;
    button.innerHTML = '<span class="spinner"></span> Generating…';
    try {
      if (state.demo) {
        const week = makeDemoData(7);
        const today = new Date();
        const monday = new Date(today);
        monday.setUTCDate(monday.getUTCDate() - ((monday.getUTCDay() + 6) % 7) - 7);
        const sunday = new Date(monday);
        sunday.setUTCDate(sunday.getUTCDate() + 6);
        const generated = {
          id: Date.now(),
          week_start: monday.toISOString().slice(0, 10),
          week_end: sunday.toISOString().slice(0, 10),
          total_questions: week.kpis.weeklyQuestions,
          unique_students: week.kpis.weeklyUniqueStudents,
          ai_summary: "Demo preview: registration and course pricing generated the most repeated questions this week. Account access and video playback remain notable support needs.",
          insights_and_recommendations: {
            top_struggles: ["Students often need help finding grade-specific registration and fee information.", "Login recovery questions recur throughout the week.", "Some students reported lesson video playback issues."],
            activity_patterns: ["Question volume peaks in the afternoon in this synthetic dataset.", "Demand is steady across the past seven days."],
            recommendations: ["Make the registration and pricing steps easier to find.", "Review password reset guidance and common video troubleshooting steps.", "Follow up on the flagged payment and lesson access questions."],
          },
        };
        state.reports = [generated, ...state.reports.filter((item) => item.week_start !== generated.week_start)];
        renderReports(state.reports);
      } else {
        const payload = await (await request("/api/reports/generate", { method: "POST" })).json();
        state.reports = [payload.report, ...state.reports.filter((item) => item.week_start !== payload.report.week_start)];
        renderReports(state.reports);
      }
      $("#report-section").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      showBanner(error.message, true);
    } finally {
      button.disabled = false;
      button.innerHTML = "<span>✦</span> Generate weekly report";
    }
  }
  async function initialize() {
    try {
      const health = await (await fetch("/api/health", { cache: "no-store" })).json();
      if (!health.configured) {
        setDemoMode();
        renderReports([{
          id: "demo", week_start: dayText(6), week_end: dayText(0), total_questions: 86, unique_students: 31,
          ai_summary: "Demo preview: registration and course pricing generated the most repeated questions this week. Account access and video playback remain notable support needs.",
          insights_and_recommendations: {
            top_struggles: ["Students need clearer grade-specific registration and fee information.", "Login recovery questions recur across the week.", "Some lesson videos did not load for students."],
            activity_patterns: ["Questions are most active in the afternoon in this sample dataset.", "Activity is spread across the week with a weekday increase."],
            recommendations: ["Surface registration and course pricing steps inside the app.", "Review password reset instructions and video troubleshooting.", "Follow up on flagged lesson access and payment questions."],
          },
        }]);
        await loadDashboard();
        return;
      }
      $("#setup-banner").classList.add("hidden");
      if (!health.databaseReady) {
        showBanner("Vercel cannot connect to Neon. Check DATABASE_URL in the correct Vercel environment (Preview or Production), then redeploy.");
        return;
      }
      if (!health.schemaReady) {
        showBanner("Neon is connected, but the analytics tables are missing. Run `npm run db:setup` in vercel-analytics against this same database, then reload.");
        return;
      }
      if (!health.dashboardAuthConfigured) {
        showBanner("Neon is connected, but ANALYTICS_API_TOKEN is missing. Add it in Vercel Project Settings → Environment Variables, then redeploy.");
        return;
      }
      if (!state.token) {
        needsLogin();
        return;
      }
      await loadDashboard();
    } catch (error) {
      showBanner("Could not reach the analytics API. Check the Vercel deployment and network connection.", true);
    }
  }

  $("#auth-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const token = $("#auth-token").value.trim();
    $("#auth-error").textContent = "";
    try {
      const response = await fetch("/api/analytics?period=7", { headers: { Authorization: `Bearer ${token}` } });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const message = response.status === 401
          ? "Token not accepted. Enter the exact ANALYTICS_API_TOKEN from this Vercel deployment's environment variables."
          : payload.error || `Analytics API returned ${response.status}.`;
        throw new Error(message);
      }
      state.token = token;
      sessionStorage.setItem("futurex-analytics-token", token);
      $("#auth-dialog").close();
      await loadDashboard();
    } catch (error) { $("#auth-error").textContent = error.message; }
  });
  $("#period-select").addEventListener("change", () => {
    const custom = $("#period-select").value === "custom";
    $("#custom-range").classList.toggle("hidden", !custom);
    if (custom) {
      $("#date-to").value = dayText(0);
      $("#date-from").value = dayText(6);
    }
    state.page = 1;
    loadDashboard();
  });
  ["#date-from", "#date-to"].forEach((selector) => $(selector).addEventListener("change", () => {
    state.page = 1;
    loadDashboard();
  }));
  $("#category-filter").addEventListener("change", () => { state.page = 1; loadQuestions(); });
  $("#unanswered-filter").addEventListener("change", () => { state.page = 1; loadQuestions(); });
  let searchTimer;
  $("#question-search").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { state.page = 1; loadQuestions().catch((error) => showBanner(error.message, true)); }, 250);
  });
  $("#prev-page").addEventListener("click", () => { if (state.page > 1) { state.page -= 1; loadQuestions(); } });
  $("#next-page").addEventListener("click", () => { if (state.page < state.pages) { state.page += 1; loadQuestions(); } });
  $("#export-csv").addEventListener("click", downloadCsv);
  $("#generate-report").addEventListener("click", generateReport);
  $("#print-report").addEventListener("click", () => window.print());
  $("#report-select").addEventListener("change", () => renderReports(state.reports));
  $("#theme-button").addEventListener("click", () => {
    document.body.classList.toggle("dark");
    localStorage.setItem("futurex-analytics-theme", document.body.classList.contains("dark") ? "dark" : "light");
    if (state.analytics) renderCharts(state.analytics);
  });
  $("#menu-button").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  $("#sidebar").querySelectorAll(".nav-link").forEach((link) => link.addEventListener("click", () => $("#sidebar").classList.remove("open")));
  $("#close-drawer").addEventListener("click", closeQuestion);
  $("#drawer-overlay").addEventListener("click", closeQuestion);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeQuestion(); });
  initialize();
})();
