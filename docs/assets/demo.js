/* Demo page: calls src/serve.py (/health, /classify) from the browser.
   Material's instant navigation swaps pages without reloading, so set up on every page view. */
(function () {
  var KEY = "qlora-demo-api";

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function load(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function save(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } }

  function call(base, path, opts, ms) {
    var ctrl = new AbortController();
    var timer = setTimeout(function () { ctrl.abort(); }, ms || 120000);
    opts = opts || {};
    opts.signal = ctrl.signal;
    return fetch(base.replace(/\/+$/, "") + path, opts).then(function (r) {
      clearTimeout(timer);
      return r.json().catch(function () { return {}; }).then(function (body) {
        if (!r.ok) {
          var d = body.detail;
          if (Array.isArray(d)) d = d.map(function (x) { return x.msg; }).join("; ");
          throw { status: r.status, message: d || r.statusText };
        }
        return body;
      });
    }, function (e) {
      clearTimeout(timer);
      throw { status: 0, message: e.name === "AbortError" ? "Hết thời gian chờ" : "Không kết nối được API" };
    });
  }

  function render(r) {
    var labels = Object.keys(r.probs);
    return '<p class="dm-meta">' + Math.round(r.latency_ms) + " ms</p>" +
      '<p class="dm-label">' + esc(r.label) + "</p>" +
      '<div class="dm-probs">' + labels.map(function (l) {
        var p = r.probs[l];
        return '<div class="dm-prob' + (l === r.label ? " win" : "") + '"><b>' + esc(l) + "</b>" +
          '<span class="dm-track"><span class="dm-bar-s" style="width:' + Math.round(p * 100) + '%"></span></span>' +
          "<span>" + (p * 100).toFixed(1) + "%</span></div>";
      }).join("") + "</div>" +
      '<p class="dm-note">Model tự sinh: <code>' + esc(r.generated || "(rỗng)") + "</code>" +
      (r.generated && r.generated.indexOf(r.label) !== 0 ? " · khác nhãn có xác suất cao nhất" : "") + "</p>";
  }

  function setup(root) {
    if (root.dataset.ready) return;
    root.dataset.ready = "1";
    var url = root.querySelector(".dm-url"), dot = root.querySelector(".dm-dot"),
      status = root.querySelector(".dm-status"), out = root.querySelector(".dm-out"),
      q = root.querySelector(".dm-q"), send = root.querySelector(".dm-send");
    url.value = load(KEY) || url.value;

    function check() {
      dot.dataset.state = "wait";
      status.textContent = "Đang kiểm tra API…";
      call(url.value, "/health", {}, 4000).then(function (h) {
        dot.dataset.state = "ok";
        status.textContent = "API đang chạy · " + h.model + " · " + h.device;
      }, function () {
        dot.dataset.state = "off";
        status.textContent = "Chưa kết nối được API (cần chạy trên máy có GPU + SSH tunnel). Xem mục Bật API và Bản ghi bên dưới.";
      });
    }

    url.addEventListener("change", function () { save(KEY, url.value.trim()); check(); });
    root.querySelector(".dm-recheck").addEventListener("click", check);
    root.querySelectorAll(".dm-chips button").forEach(function (b) {
      b.addEventListener("click", function () { q.value = b.textContent; q.focus(); });
    });
    q.addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); root.querySelector(".dm-form").requestSubmit(); }
    });
    root.querySelector(".dm-form").addEventListener("submit", function (e) {
      e.preventDefault();
      var text = q.value.trim();
      if (!text) return;
      send.disabled = true;
      out.innerHTML = '<p class="dm-meta">Đang phân loại…</p>';
      call(url.value, "/classify", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: text })
      }).then(function (r) { out.innerHTML = render(r); }, function (err) {
        out.innerHTML = '<p class="dm-err"><b>' + (err.status ? "HTTP " + err.status : "Lỗi kết nối") + ":</b> " +
          esc(err.message) + (err.status === 0 ? " Kiểm tra <code>uvicorn src.serve:app</code> đang chạy và SSH tunnel cổng 8001." : "") + "</p>";
      }).then(function () { send.disabled = false; });
    });
    check();
  }

  function init() {
    var root = document.getElementById("qlora-demo");
    if (root) setup(root);
  }
  if (window.document$) window.document$.subscribe(init); else document.addEventListener("DOMContentLoaded", init);
})();
