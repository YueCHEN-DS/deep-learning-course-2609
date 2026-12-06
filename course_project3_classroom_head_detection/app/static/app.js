/**
 * Unified Classroom Head Detection & Annotation Engine
 * - Path-Aware Base Routing (Supports Root & Subpaths like /class/face_rec/)
 * - Security Access Code Auth Gatekeeper
 */

class UnifiedApp {
  constructor() {
    this.activeTab = "inference";
    this.systemInfo = null;

    // Base Path and Security Auth
    this.basePath = this.resolveBasePath();
    this.authCode = sessionStorage.getItem("classroom_auth_code") || "";

    // Inference State
    this.inferImages = [];
    this.currentInferIndex = 0;
    this.currentInferImgElement = null;
    this.customUploadedImage = null;
    this.lastDetections = [];
    this.lastGroundTruth = [];

    // Annotation State
    this.annoImages = [];
    this.currentAnnoIndex = 0;
    this.currentAnnoImgElement = null;
    this.annoBoxes = [];
    this.selectedBoxId = null;
    this.annoZoom = 1.0;
    this.annoPanX = 0;
    this.annoPanY = 0;

    // Webcam State
    this.isCameraRunning = false;
    this.camStream = null;
    this.camProcessing = false;
    this.camLastTime = performance.now();
    this.camFps = 0.0;

    // Mode State
    this.inferMode = "single"; // "single" or "compare"
    this.lastCompareData = null;

    this.initElements();
    this.initTabs();
    this.initAuth();
    this.fetchSystemInfo();
    this.initInferencePlayground();
    this.initAnnotationStudio();
    this.initWebcamStream();
    this.loadBenchmarkGallery();

    window.addEventListener("resize", () => {
      if (this.activeTab === "inference") {
        if (this.inferMode === "single") this.fitInferScreen();
        else this.fitCompareScreens();
      } else if (this.activeTab === "annotate") {
        this.fitAnnoScreen();
      }
    });
  }

  resolveBasePath() {
    let p = window.location.pathname;
    if (p.endsWith('/')) p = p.slice(0, -1);
    return p;
  }

  apiUrl(endpoint) {
    return `${this.basePath}${endpoint}`;
  }

  imageUrl(url) {
    const full = url.startsWith("http") ? url : this.apiUrl(url);
    if (!this.authCode) return full;
    const sep = full.includes("?") ? "&" : "?";
    return `${full}${sep}auth=${encodeURIComponent(this.authCode)}`;
  }

  async fetchApi(endpoint, options = {}) {
    options.headers = options.headers || {};
    if (this.authCode) {
      if (options.headers instanceof Headers) {
        options.headers.set("X-Access-Code", this.authCode);
      } else {
        options.headers["X-Access-Code"] = this.authCode;
      }
    }
    const res = await fetch(this.apiUrl(endpoint), options);
    if (res.status === 401) {
      this.promptAuthModal("Access code required or invalid. Please re-enter code.");
    }
    return res;
  }

  initElements() {
    this.toastEl = document.getElementById("toast");
    this.hardwareBadge = document.getElementById("hardwareBadge");

    // Mode Toggle Elements
    this.modeSingleBtn = document.getElementById("modeSingleBtn");
    this.modeCompareBtn = document.getElementById("modeCompareBtn");
    this.singleModelSection = document.getElementById("singleModelSection");
    this.compareModelSection = document.getElementById("compareModelSection");
    this.singleMetricsSection = document.getElementById("singleMetricsSection");
    this.inferSingleViewport = document.getElementById("inferSingleViewport");
    this.inferCompareViewport = document.getElementById("inferCompareViewport");

    // Compare Canvas & Stats
    this.compareCanvasA = document.getElementById("compareCanvasA");
    this.compareCtxA = this.compareCanvasA ? this.compareCanvasA.getContext("2d") : null;
    this.compareCanvasB = document.getElementById("compareCanvasB");
    this.compareCtxB = this.compareCanvasB ? this.compareCanvasB.getContext("2d") : null;
    this.compareBoxA = document.getElementById("compareBoxA");
    this.compareBoxB = document.getElementById("compareBoxB");

    this.compareCountA = document.getElementById("compareCountA");
    this.compareLatencyA = document.getElementById("compareLatencyA");
    this.compareCountB = document.getElementById("compareCountB");
    this.compareLatencyB = document.getElementById("compareLatencyB");

    this.deltaCountVal = document.getElementById("deltaCountVal");
    this.deltaSpeedVal = document.getElementById("deltaSpeedVal");
    this.deltaAgreementVal = document.getElementById("deltaAgreementVal");

    // Inference Elements
    this.inferCanvas = document.getElementById("inferCanvas");
    this.inferCtx = this.inferCanvas ? this.inferCanvas.getContext("2d") : null;
    this.inferViewport = document.getElementById("inferSingleViewport") || document.getElementById("inferViewport");
    this.inferModelSelect = document.getElementById("inferModelSelect");
    this.inferSplitSelect = document.getElementById("inferSplitSelect");
    this.confSlider = document.getElementById("confSlider");
    this.confVal = document.getElementById("confVal");
    this.iouSlider = document.getElementById("iouSlider");
    this.iouVal = document.getElementById("iouVal");
    this.runInferenceBtn = document.getElementById("runInferenceBtn");
    this.uploadInput = document.getElementById("uploadInput");
    this.inferCount = document.getElementById("inferCount");
    this.inferCountVal = document.getElementById("inferCountVal");
    this.inferLatency = document.getElementById("inferLatency");
    this.inferFps = document.getElementById("inferFps");
    this.inferImageList = document.getElementById("inferImageList");
    this.inferSearchInput = document.getElementById("inferSearchInput");

    // Annotation Elements
    this.annoCanvas = document.getElementById("annotationCanvas");
    this.annoCtx = this.annoCanvas ? this.annoCanvas.getContext("2d") : null;
    this.annoViewport = document.getElementById("viewport");
    this.splitSelect = document.getElementById("splitSelect");
    this.prevBtn = document.getElementById("prevBtn");
    this.nextBtn = document.getElementById("nextBtn");
    this.navCounter = document.getElementById("navCounter");
    this.fileNameEl = document.getElementById("fileName");
    this.boxCountBadge = document.getElementById("boxCountBadge");
    this.labelStatusBadge = document.getElementById("labelStatusBadge");
    this.zoomInBtn = document.getElementById("zoomInBtn");
    this.zoomOutBtn = document.getElementById("zoomOutBtn");
    this.zoomLevelText = document.getElementById("zoomLevelText");
    this.fitScreenBtn = document.getElementById("fitScreenBtn");
    this.deleteBoxBtn = document.getElementById("deleteBoxBtn");
    this.saveBtn = document.getElementById("saveBtn");
    this.exportBtn = document.getElementById("exportBtn");
    this.imageListEl = document.getElementById("imageList");
    this.searchInput = document.getElementById("searchInput");

    // Webcam Elements
    this.webcamVideo = document.getElementById("webcamVideo");
    this.webcamCanvas = document.getElementById("webcamCanvas");
    this.webcamCtx = this.webcamCanvas ? this.webcamCanvas.getContext("2d") : null;
    this.camModelSelect = document.getElementById("camModelSelect");
    this.startCamBtn = document.getElementById("startCamBtn");
    this.stopCamBtn = document.getElementById("stopCamBtn");
    this.snapCamBtn = document.getElementById("snapCamBtn");
    this.camFpsText = document.getElementById("camFpsText");
    this.camCountText = document.getElementById("camCountText");
    this.camLatencyText = document.getElementById("camLatencyText");

    // Auth Elements
    this.authModal = document.getElementById("authModal");
    this.authForm = document.getElementById("authForm");
    this.authCodeInput = document.getElementById("authCodeInput");
    this.authErrorMsg = document.getElementById("authErrorMsg");
    this.authBtn = document.getElementById("authBtn");
    this.togglePwdBtn = document.getElementById("togglePasswordBtn");
  }

  showToast(msg, type = "info") {
    this.toastEl.textContent = msg;
    this.toastEl.className = `toast ${type}`;
    setTimeout(() => { this.toastEl.className = "toast hidden"; }, 3000);
  }

  initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));

        btn.classList.add("active");
        const tabId = `tab-${btn.dataset.tab}`;
        const target = document.getElementById(tabId);
        if (target) target.classList.add("active");
        this.activeTab = btn.dataset.tab;

        if (this.activeTab === "annotate") this.fitAnnoScreen();
        if (this.activeTab === "inference") {
          if (this.inferMode === "single") this.fitInferScreen();
          else this.fitCompareScreens();
        }
      });
    });
  }

  initAuth() {
    if (this.togglePwdBtn && this.authCodeInput) {
      this.togglePwdBtn.addEventListener("click", () => {
        const isPwd = this.authCodeInput.type === "password";
        this.authCodeInput.type = isPwd ? "text" : "password";
        this.togglePwdBtn.textContent = isPwd ? "🙈" : "👁️";
      });
    }

    if (this.authBtn) {
      this.authBtn.addEventListener("click", () => {
        this.promptAuthModal();
      });
    }

    if (this.authForm) {
      this.authForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const code = this.authCodeInput.value.trim();
        if (!code) return;

        try {
          const res = await fetch(this.apiUrl("/api/auth/verify"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ code })
          });
          const data = await res.json();
          if (res.ok && data.status === "authorized") {
            this.authCode = code;
            sessionStorage.setItem("classroom_auth_code", code);
            this.authModal.classList.add("hidden");
            this.updateAuthStatus(true);
            this.showToast("Platform unlocked successfully!", "success");
            this.fetchSystemInfo();
            if (this.inferImages.length === 0) this.loadInferImages();
            if (this.annoImages.length === 0) this.loadAnnoImages();
            this.loadBenchmarkGallery();
          } else {
            this.authErrorMsg.textContent = data.error || "Incorrect access code. Please try again.";
            this.authErrorMsg.classList.remove("hidden");
          }
        } catch (err) {
          this.authErrorMsg.textContent = "Network error connecting to auth verification.";
          this.authErrorMsg.classList.remove("hidden");
        }
      });
    }

    if (!this.authCode) {
      this.promptAuthModal();
    } else {
      this.updateAuthStatus(true);
    }
  }

  promptAuthModal(msg = "") {
    if (this.authModal) {
      this.authModal.classList.remove("hidden");
      if (this.authErrorMsg) {
        if (msg) {
          this.authErrorMsg.textContent = msg;
          this.authErrorMsg.classList.remove("hidden");
        } else {
          this.authErrorMsg.classList.add("hidden");
        }
      }
      if (this.authCodeInput) {
        this.authCodeInput.value = this.authCode || "";
        this.authCodeInput.focus();
      }
    }
    this.updateAuthStatus(false);
  }

  updateAuthStatus(isAuthed) {
    if (!this.authBtn) return;
    if (isAuthed) {
      this.authBtn.textContent = "🔒 Authorized";
      this.authBtn.classList.remove("locked");
    } else {
      this.authBtn.textContent = "🔓 Enter Passcode";
      this.authBtn.classList.add("locked");
    }
  }

  async fetchSystemInfo() {
    try {
      const res = await this.fetchApi("/api/system");
      if (!res.ok) return;
      const d = await res.json();
      this.systemInfo = d;
      let badgeText = d.device_name;
      if (d.has_cuda) badgeText += ` (${d.vram_gb} GB VRAM)`;
      this.hardwareBadge.textContent = `⚡ Engine: ${badgeText}`;
    } catch (e) {
      this.hardwareBadge.textContent = "⚡ Engine: Remote Host";
    }
  }

  // ==========================================
  // TAB 1: INFERENCE PLAYGROUND
  // ==========================================

  initInferencePlayground() {
    if (this.modeSingleBtn) {
      this.modeSingleBtn.addEventListener("click", () => this.setInferMode("single"));
    }
    if (this.modeCompareBtn) {
      this.modeCompareBtn.addEventListener("click", () => this.setInferMode("compare"));
    }

    if (this.inferModelSelect) {
      this.inferModelSelect.addEventListener("change", () => {
        if (this.inferMode === "single") this.runInference();
      });
    }

    this.confSlider.addEventListener("input", (e) => {
      this.confVal.textContent = e.target.value;
    });
    this.iouSlider.addEventListener("input", (e) => {
      this.iouVal.textContent = e.target.value;
    });

    this.inferSplitSelect.addEventListener("change", () => this.loadInferImages());
    this.runInferenceBtn.addEventListener("click", () => {
      if (this.inferMode === "compare") this.runComparison();
      else this.runInference();
    });

    this.uploadInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (evt) => {
        const img = new Image();
        img.src = evt.target.result;
        img.onload = () => {
          this.customUploadedImage = { img, base64: evt.target.result };
          this.currentInferImgElement = img;
          if (this.inferMode === "compare") {
            this.fitCompareScreens();
            this.runComparison();
          } else {
            this.fitInferScreen();
            this.runInference();
          }
        };
      };
      reader.readAsDataURL(file);
    });

    this.inferSearchInput.addEventListener("input", (e) => {
      const q = e.target.value.toLowerCase();
      this.inferImageList.querySelectorAll(".image-list-item").forEach((it) => {
        it.style.display = it.textContent.toLowerCase().includes(q) ? "flex" : "none";
      });
    });

    if (this.authCode) {
      this.loadInferImages();
    }
  }

  setInferMode(mode) {
    this.inferMode = mode;
    if (mode === "single") {
      if (this.modeSingleBtn) this.modeSingleBtn.classList.add("active");
      if (this.modeCompareBtn) this.modeCompareBtn.classList.remove("active");
      if (this.singleModelSection) this.singleModelSection.classList.remove("hidden");
      if (this.singleMetricsSection) this.singleMetricsSection.classList.remove("hidden");
      if (this.compareModelSection) this.compareModelSection.classList.add("hidden");
      if (this.inferSingleViewport) this.inferSingleViewport.classList.remove("hidden");
      if (this.inferCompareViewport) this.inferCompareViewport.classList.add("hidden");
      this.runInferenceBtn.textContent = "⚡ Run Detection";
      this.fitInferScreen();
      if (this.currentInferImgElement) this.runInference();
    } else {
      if (this.modeSingleBtn) this.modeSingleBtn.classList.remove("active");
      if (this.modeCompareBtn) this.modeCompareBtn.classList.add("active");
      if (this.singleModelSection) this.singleModelSection.classList.add("hidden");
      if (this.singleMetricsSection) this.singleMetricsSection.classList.add("hidden");
      if (this.compareModelSection) this.compareModelSection.classList.remove("hidden");
      if (this.inferSingleViewport) this.inferSingleViewport.classList.add("hidden");
      if (this.inferCompareViewport) this.inferCompareViewport.classList.remove("hidden");
      this.runInferenceBtn.textContent = "⚔️ Compare Models";
      this.fitCompareScreens();
      if (this.currentInferImgElement) this.runComparison();
    }
  }

  async loadInferImages() {
    try {
      const split = this.inferSplitSelect.value;
      const res = await this.fetchApi(`/api/images?split=${encodeURIComponent(split)}`);
      if (!res.ok) return;
      const data = await res.json();
      this.inferImages = data.images || [];
      this.renderInferSidebar();
      if (this.inferImages.length > 0) {
        this.loadInferImage(0);
      }
    } catch (e) {
      console.error(e);
    }
  }

  renderInferSidebar() {
    this.inferImageList.innerHTML = "";
    this.inferImages.forEach((img, idx) => {
      const li = document.createElement("li");
      li.className = `image-list-item ${idx === this.currentInferIndex ? "active" : ""}`;
      li.textContent = img.filename;
      li.addEventListener("click", () => this.loadInferImage(idx));
      this.inferImageList.appendChild(li);
    });
  }

  loadInferImage(idx) {
    this.currentInferIndex = idx;
    this.customUploadedImage = null;
    const cur = this.inferImages[idx];
    this.inferImageList.querySelectorAll(".image-list-item").forEach((it, i) => {
      it.classList.toggle("active", i === idx);
    });

    const img = new Image();
    img.src = this.imageUrl(`/api/image?path=${encodeURIComponent(cur.rel_path)}`);
    img.onload = () => {
      this.currentInferImgElement = img;
      if (this.inferMode === "compare") {
        this.fitCompareScreens();
        this.runComparison();
      } else {
        this.fitInferScreen();
        this.runInference();
      }
    };
  }

  fitInferScreen() {
    if (!this.currentInferImgElement || !this.inferCanvas) return;
    const vpW = this.inferViewport.clientWidth;
    const vpH = this.inferViewport.clientHeight;
    this.inferCanvas.width = vpW;
    this.inferCanvas.height = vpH;
    this.renderInfer();
  }

  async runInference() {
    if (!this.currentInferImgElement) return;

    this.runInferenceBtn.disabled = true;
    this.runInferenceBtn.textContent = "Detecting...";

    const modelName = this.inferModelSelect.value;
    const conf = parseFloat(this.confSlider.value);
    const iou = parseFloat(this.iouSlider.value);

    const payload = {
      model: modelName,
      conf: conf,
      iou: iou
    };

    if (this.customUploadedImage) {
      payload.image_base64 = this.customUploadedImage.base64;
    } else {
      payload.image_path = this.inferImages[this.currentInferIndex].rel_path;
    }

    try {
      const res = await this.fetchApi("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error("Inference returned status " + res.status);
      const data = await res.json();
      this.lastDetections = data.detections || [];
      this.lastGroundTruth = data.ground_truth || [];

      this.inferCount.textContent = data.head_count;
      if (this.inferCountVal) this.inferCountVal.textContent = data.head_count;
      this.inferLatency.textContent = `${data.latency_ms} ms`;
      this.inferFps.textContent = data.fps;

      this.renderInfer();
    } catch (e) {
      this.showToast("Inference error: " + e.message, "error");
    } finally {
      this.runInferenceBtn.disabled = false;
      this.runInferenceBtn.textContent = "⚡ Run Detection";
    }
  }

  renderInfer() {
    if (!this.currentInferImgElement || !this.inferCtx) return;
    const vpW = this.inferCanvas.width;
    const vpH = this.inferCanvas.height;
    const imgW = this.currentInferImgElement.naturalWidth;
    const imgH = this.currentInferImgElement.naturalHeight;

    const scale = Math.min((vpW - 40) / imgW, (vpH - 40) / imgH, 1.2);
    const panX = (vpW - imgW * scale) / 2;
    const panY = (vpH - imgH * scale) / 2;

    this.inferCtx.clearRect(0, 0, vpW, vpH);
    this.inferCtx.save();
    this.inferCtx.translate(panX, panY);
    this.inferCtx.scale(scale, scale);

    // Draw base image
    this.inferCtx.drawImage(this.currentInferImgElement, 0, 0, imgW, imgH);

    // 1. Draw Ground Truth boxes in Cyan (dashed)
    this.lastGroundTruth.forEach((gt) => {
      this.inferCtx.strokeStyle = "#38bdf8";
      this.inferCtx.lineWidth = 1.5 / scale;
      this.inferCtx.setLineDash([4 / scale, 4 / scale]);
      this.inferCtx.strokeRect(gt.xmin, gt.ymin, gt.xmax - gt.xmin, gt.ymax - gt.ymin);
    });
    this.inferCtx.setLineDash([]);

    // Theme color based on model
    const curModel = this.inferModelSelect ? this.inferModelSelect.value : "final_classroom_model.pt";
    let themeColor = "#22c55e";
    let fillRgba = "rgba(34, 197, 94, 0.12)";
    if (curModel.includes("optimized")) {
      themeColor = "#a855f7";
      fillRgba = "rgba(168, 85, 247, 0.15)";
    } else if (curModel.includes("baseline")) {
      themeColor = "#f59e0b";
      fillRgba = "rgba(245, 158, 11, 0.12)";
    }

    // 2. Draw Predictions
    this.lastDetections.forEach((d) => {
      const bw = d.xmax - d.xmin;
      const bh = d.ymax - d.ymin;

      this.inferCtx.fillStyle = fillRgba;
      this.inferCtx.fillRect(d.xmin, d.ymin, bw, bh);

      this.inferCtx.strokeStyle = themeColor;
      this.inferCtx.lineWidth = 2.0 / scale;
      this.inferCtx.strokeRect(d.xmin, d.ymin, bw, bh);

      // Label badge
      const fontSize = Math.max(10, 11 / scale);
      this.inferCtx.font = `600 ${fontSize}px sans-serif`;
      const txt = `head ${d.confidence}`;
      const tw = this.inferCtx.measureText(txt).width + 6 / scale;
      const th = fontSize + 4 / scale;

      this.inferCtx.fillStyle = themeColor;
      this.inferCtx.fillRect(d.xmin, Math.max(0, d.ymin - th), tw, th);
      this.inferCtx.fillStyle = "#ffffff";
      this.inferCtx.fillText(txt, d.xmin + 3 / scale, Math.max(fontSize, d.ymin - 2 / scale));
    });

    this.inferCtx.restore();

    // 3. Draw Count HUD Badge on Canvas (Top-Left)
    const count = this.lastDetections ? this.lastDetections.length : 0;
    if (this.inferCountVal) {
      this.inferCountVal.textContent = count;
    }

    this.inferCtx.save();
    const bx = 16;
    const by = 16;
    const bw = 126;
    const bh = 38;
    const radius = 8;

    this.inferCtx.fillStyle = "rgba(15, 23, 42, 0.88)";
    this.inferCtx.beginPath();
    if (this.inferCtx.roundRect) {
      this.inferCtx.roundRect(bx, by, bw, bh, radius);
    } else {
      this.inferCtx.rect(bx, by, bw, bh);
    }
    this.inferCtx.fill();

    this.inferCtx.strokeStyle = themeColor;
    this.inferCtx.lineWidth = 1.5;
    this.inferCtx.stroke();

    // Indicator dot
    this.inferCtx.fillStyle = themeColor;
    this.inferCtx.beginPath();
    this.inferCtx.arc(bx + 16, by + bh / 2, 4, 0, Math.PI * 2);
    this.inferCtx.fill();

    // Label
    this.inferCtx.font = "600 13px 'JetBrains Mono', monospace, sans-serif";
    this.inferCtx.fillStyle = "#94a3b8";
    this.inferCtx.textBaseline = "middle";
    this.inferCtx.fillText("Count:", bx + 28, by + bh / 2);

    // Number
    this.inferCtx.font = "bold 17px 'JetBrains Mono', monospace, sans-serif";
    this.inferCtx.fillStyle = themeColor;
    this.inferCtx.fillText(String(count), bx + 82, by + bh / 2);

    this.inferCtx.restore();
  }

  // ==========================================
  // DUAL-MODEL COMPARISON PLAYGROUND
  // ==========================================

  fitCompareScreens() {
    if (!this.compareBoxA || !this.compareBoxB || !this.compareCanvasA || !this.compareCanvasB) return;
    const wA = this.compareBoxA.clientWidth || 400;
    const hA = this.compareBoxA.clientHeight || 500;
    this.compareCanvasA.width = wA;
    this.compareCanvasA.height = hA;

    const wB = this.compareBoxB.clientWidth || 400;
    const hB = this.compareBoxB.clientHeight || 500;
    this.compareCanvasB.width = wB;
    this.compareCanvasB.height = hB;

    this.renderCompare();
  }

  async runComparison() {
    if (!this.currentInferImgElement) return;

    this.runInferenceBtn.disabled = true;
    this.runInferenceBtn.textContent = "Comparing...";

    const conf = parseFloat(this.confSlider.value);
    const iou = parseFloat(this.iouSlider.value);

    const payload = {
      model_a: "final_classroom_model.pt",
      model_b: "optimized_classroom_model.pt",
      conf: conf,
      iou: iou
    };

    if (this.customUploadedImage) {
      payload.image_base64 = this.customUploadedImage.base64;
    } else {
      payload.image_path = this.inferImages[this.currentInferIndex].rel_path;
    }

    try {
      const res = await this.fetchApi("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error("Comparison returned status " + res.status);
      const data = await res.json();
      this.lastCompareData = data;

      // Update pane A stats
      if (this.compareCountA) this.compareCountA.textContent = data.model_a.head_count;
      if (this.compareLatencyA) this.compareLatencyA.textContent = `${data.model_a.latency_ms} ms`;

      // Update pane B stats
      if (this.compareCountB) this.compareCountB.textContent = data.model_b.head_count;
      if (this.compareLatencyB) this.compareLatencyB.textContent = `${data.model_b.latency_ms} ms`;

      // Update delta banner
      const d = data.delta;
      if (this.deltaCountVal) {
        const sign = d.head_count_diff > 0 ? "+" : "";
        this.deltaCountVal.textContent = `${sign}${d.head_count_diff} heads`;
        this.deltaCountVal.className = `delta-val ${d.head_count_diff >= 0 ? "text-green" : "text-accent"}`;
      }
      if (this.deltaSpeedVal) {
        const sign = d.speedup_pct > 0 ? "+" : "";
        this.deltaSpeedVal.textContent = `${sign}${d.speedup_pct}%`;
        this.deltaSpeedVal.className = `delta-val ${d.speedup_pct >= 0 ? "text-green" : "text-accent"}`;
      }
      if (this.deltaAgreementVal) {
        this.deltaAgreementVal.textContent = `${d.agreement_pct}%`;
      }

      this.fitCompareScreens();
      this.renderCompare();
    } catch (e) {
      this.showToast("Comparison error: " + e.message, "error");
    } finally {
      this.runInferenceBtn.disabled = false;
      this.runInferenceBtn.textContent = "⚔️ Compare Models";
    }
  }

  renderCompare() {
    if (!this.currentInferImgElement || !this.lastCompareData) return;

    const data = this.lastCompareData;
    const gt = data.ground_truth || [];

    // Render Model A (User)
    this.renderSingleModelToCanvas(
      this.compareCtxA,
      this.compareCanvasA,
      data.model_a.detections || [],
      gt,
      "#22c55e",
      "👤 My Model",
      data.model_a.head_count,
      data.model_a.latency_ms
    );

    // Render Model B (Colleague)
    this.renderSingleModelToCanvas(
      this.compareCtxB,
      this.compareCanvasB,
      data.model_b.detections || [],
      gt,
      "#a855f7",
      "🤝 Colleague",
      data.model_b.head_count,
      data.model_b.latency_ms
    );
  }

  renderSingleModelToCanvas(ctx, canvas, detections, groundTruth, color, labelPrefix, count, latency) {
    if (!ctx || !canvas || !this.currentInferImgElement) return;

    const vpW = canvas.width;
    const vpH = canvas.height;
    const imgW = this.currentInferImgElement.naturalWidth;
    const imgH = this.currentInferImgElement.naturalHeight;

    const scale = Math.min((vpW - 24) / imgW, (vpH - 24) / imgH, 1.2);
    const panX = (vpW - imgW * scale) / 2;
    const panY = (vpH - imgH * scale) / 2;

    ctx.clearRect(0, 0, vpW, vpH);
    ctx.save();
    ctx.translate(panX, panY);
    ctx.scale(scale, scale);

    // Base image
    ctx.drawImage(this.currentInferImgElement, 0, 0, imgW, imgH);

    // Ground truth in cyan
    if (groundTruth && groundTruth.length > 0) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5 / scale;
      ctx.setLineDash([4 / scale, 4 / scale]);
      groundTruth.forEach((g) => {
        ctx.strokeRect(g.xmin, g.ymin, g.xmax - g.xmin, g.ymax - g.ymin);
      });
      ctx.setLineDash([]);
    }

    // Detections
    const isPurple = color === "#a855f7";
    const bgFill = isPurple ? "rgba(168, 85, 247, 0.14)" : "rgba(34, 197, 94, 0.12)";
    const fontSize = Math.max(10, 11 / scale);

    detections.forEach((d) => {
      const bw = d.xmax - d.xmin;
      const bh = d.ymax - d.ymin;

      ctx.fillStyle = bgFill;
      ctx.fillRect(d.xmin, d.ymin, bw, bh);

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.0 / scale;
      ctx.strokeRect(d.xmin, d.ymin, bw, bh);

      ctx.font = `600 ${fontSize}px sans-serif`;
      const txt = `head ${d.confidence}`;
      const tw = ctx.measureText(txt).width + 6 / scale;
      const th = fontSize + 4 / scale;

      ctx.fillStyle = color;
      ctx.fillRect(d.xmin, Math.max(0, d.ymin - th), tw, th);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(txt, d.xmin + 3 / scale, Math.max(fontSize, d.ymin - 2 / scale));
    });

    ctx.restore();

    // Top-Left HUD Badge
    ctx.save();
    const bx = 12;
    const by = 12;
    const bw = 145;
    const bh = 34;
    const radius = 6;

    ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, radius);
    else ctx.rect(bx, by, bw, bh);
    ctx.fill();

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(bx + 14, by + bh / 2, 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = "600 11px 'JetBrains Mono', monospace, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.textBaseline = "middle";
    ctx.fillText("Count:", bx + 24, by + bh / 2);

    ctx.font = "bold 15px 'JetBrains Mono', monospace, sans-serif";
    ctx.fillStyle = color;
    ctx.fillText(String(count), bx + 68, by + bh / 2);

    ctx.font = "500 11px 'JetBrains Mono', monospace, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`${latency}ms`, bx + 96, by + bh / 2);

    ctx.restore();
  }

  // ==========================================
  // TAB 2: ANNOTATION STUDIO
  // ==========================================

  initAnnotationStudio() {
    this.splitSelect.addEventListener("change", () => this.loadAnnoImages());
    this.prevBtn.addEventListener("click", () => this.navigateAnno(-1));
    this.nextBtn.addEventListener("click", () => this.navigateAnno(1));
    this.zoomInBtn.addEventListener("click", () => this.applyAnnoZoom(1.2));
    this.zoomOutBtn.addEventListener("click", () => this.applyAnnoZoom(0.8));
    this.fitScreenBtn.addEventListener("click", () => this.fitAnnoScreen());
    this.deleteBoxBtn.addEventListener("click", () => this.deleteAnnoBox());
    this.saveBtn.addEventListener("click", () => this.saveAnnoLabels());
    this.exportBtn.addEventListener("click", () => this.exportAnnoYolo());

    this.annoViewport.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.applyAnnoZoom(e.deltaY < 0 ? 1.15 : 0.87, e.clientX, e.clientY);
    }, { passive: false });

    if (this.authCode) {
      this.loadAnnoImages();
    }
  }

  async loadAnnoImages() {
    try {
      const split = this.splitSelect.value;
      const res = await this.fetchApi(`/api/images?split=${encodeURIComponent(split)}`);
      if (!res.ok) return;
      const data = await res.json();
      this.annoImages = data.images || [];
      this.renderAnnoSidebar();
      if (this.annoImages.length > 0) {
        this.loadAnnoImage(0);
      }
    } catch (e) {
      console.error(e);
    }
  }

  renderAnnoSidebar() {
    this.imageListEl.innerHTML = "";
    this.annoImages.forEach((img, idx) => {
      const li = document.createElement("li");
      li.className = `image-list-item ${idx === this.currentAnnoIndex ? "active" : ""}`;
      li.textContent = img.filename;
      li.addEventListener("click", () => this.loadAnnoImage(idx));
      this.imageListEl.appendChild(li);
    });
  }

  async loadAnnoImage(idx) {
    this.currentAnnoIndex = idx;
    const cur = this.annoImages[idx];
    this.fileNameEl.textContent = cur.filename;
    this.navCounter.textContent = `Image ${idx + 1} / ${this.annoImages.length}`;

    const img = new Image();
    img.src = this.imageUrl(`/api/image?path=${encodeURIComponent(cur.rel_path)}`);
    img.onload = async () => {
      this.currentAnnoImgElement = img;
      const res = await this.fetchApi(`/api/annotations?image=${encodeURIComponent(cur.rel_path)}&format=yolo`);
      if (!res.ok) return;
      const d = await res.json();
      this.annoBoxes = d.boxes || [];
      this.boxCountBadge.textContent = `${this.annoBoxes.length} heads`;
      this.labelStatusBadge.textContent = d.version === "corrected" ? "Corrected" : "Original";
      this.labelStatusBadge.className = `badge ${d.version === "corrected" ? "badge-success" : "badge-neutral"}`;
      this.fitAnnoScreen();
    };
  }

  fitAnnoScreen() {
    if (!this.currentAnnoImgElement) return;
    const vpW = this.annoViewport.clientWidth;
    const vpH = this.annoViewport.clientHeight;
    this.annoCanvas.width = vpW;
    this.annoCanvas.height = vpH;

    const imgW = this.currentAnnoImgElement.naturalWidth;
    const imgH = this.currentAnnoImgElement.naturalHeight;
    this.annoZoom = Math.min((vpW - 40) / imgW, (vpH - 40) / imgH, 1.2);
    this.annoPanX = (vpW - imgW * this.annoZoom) / 2;
    this.annoPanY = (vpH - imgH * this.annoZoom) / 2;
    this.zoomLevelText.textContent = `${Math.round(this.annoZoom * 100)}%`;
    this.renderAnno();
  }

  applyAnnoZoom(factor, cx, cy) {
    if (!this.currentAnnoImgElement) return;
    const oldZ = this.annoZoom;
    let newZ = Math.max(0.1, Math.min(5.0, this.annoZoom * factor));
    const vpRect = this.annoViewport.getBoundingClientRect();
    const x = cx !== undefined ? cx - vpRect.left : this.annoCanvas.width / 2;
    const y = cy !== undefined ? cy - vpRect.top : this.annoCanvas.height / 2;

    this.annoPanX = x - (x - this.annoPanX) * (newZ / oldZ);
    this.annoPanY = y - (y - this.annoPanY) * (newZ / oldZ);
    this.annoZoom = newZ;
    this.zoomLevelText.textContent = `${Math.round(this.annoZoom * 100)}%`;
    this.renderAnno();
  }

  renderAnno() {
    if (!this.currentAnnoImgElement) return;
    const ctx = this.annoCtx;
    ctx.clearRect(0, 0, this.annoCanvas.width, this.annoCanvas.height);
    ctx.save();
    ctx.translate(this.annoPanX, this.annoPanY);
    ctx.scale(this.annoZoom, this.annoZoom);

    ctx.drawImage(this.currentAnnoImgElement, 0, 0);

    this.annoBoxes.forEach((b) => {
      const bw = b.xmax - b.xmin;
      const bh = b.ymax - b.ymin;
      ctx.fillStyle = "rgba(0, 229, 255, 0.08)";
      ctx.fillRect(b.xmin, b.ymin, bw, bh);
      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = 1.5 / this.annoZoom;
      ctx.strokeRect(b.xmin, b.ymin, bw, bh);

      const fs = Math.max(10, 11 / this.annoZoom);
      ctx.font = `600 ${fs}px sans-serif`;
      ctx.fillStyle = "#00e5ff";
      ctx.fillRect(b.xmin, Math.max(0, b.ymin - fs - 3), 45 / this.annoZoom, fs + 3);
      ctx.fillStyle = "#ffffff";
      ctx.fillText("head:0", b.xmin + 2, Math.max(fs, b.ymin - 2));
    });

    ctx.restore();
  }

  navigateAnno(dir) {
    let n = this.currentAnnoIndex + dir;
    if (n >= 0 && n < this.annoImages.length) this.loadAnnoImage(n);
  }

  async saveAnnoLabels() {
    const cur = this.annoImages[this.currentAnnoIndex];
    try {
      const res = await this.fetchApi("/api/annotations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: cur.rel_path, boxes: this.annoBoxes })
      });
      if (!res.ok) throw new Error("Save error " + res.status);
      const d = await res.json();
      this.showToast(`Saved non-destructively: ${d.saved_path}`, "success");
    } catch (e) {
      this.showToast("Save failed", "error");
    }
  }

  exportAnnoYolo() {
    const cur = this.annoImages[this.currentAnnoIndex];
    window.location.href = this.imageUrl(`/api/export?image=${encodeURIComponent(cur.rel_path)}`);
  }

  deleteAnnoBox() {}

  // ==========================================
  // TAB 3: LIVE WEBCAM STREAM
  // ==========================================

  initWebcamStream() {
    this.startCamBtn.addEventListener("click", () => this.startCamera());
    this.stopCamBtn.addEventListener("click", () => this.stopCamera());
    this.snapCamBtn.addEventListener("click", () => this.snapCamera());
  }

  async startCamera() {
    try {
      this.camStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      this.webcamVideo.srcObject = this.camStream;
      this.webcamVideo.play();

      this.isCameraRunning = true;
      this.startCamBtn.disabled = true;
      this.stopCamBtn.disabled = false;
      this.snapCamBtn.disabled = false;

      this.webcamVideo.onloadedmetadata = () => {
        this.webcamCanvas.width = this.webcamVideo.videoWidth;
        this.webcamCanvas.height = this.webcamVideo.videoHeight;
        this.cameraLoop();
      };
      this.showToast("Webcam connected!", "success");
    } catch (e) {
      this.showToast("Could not access webcam: " + e.message, "error");
    }
  }

  stopCamera() {
    this.isCameraRunning = false;
    if (this.camStream) {
      this.camStream.getTracks().forEach((t) => t.stop());
    }
    this.startCamBtn.disabled = false;
    this.stopCamBtn.disabled = true;
    this.snapCamBtn.disabled = true;
    this.showToast("Camera stopped", "info");
  }

  snapCamera() {
    const link = document.createElement("a");
    link.download = `webcam_snap_${Date.now()}.png`;
    link.href = this.webcamCanvas.toDataURL("image/png");
    link.click();
  }

  async cameraLoop() {
    if (!this.isCameraRunning) return;

    if (!this.camProcessing) {
      this.camProcessing = true;
      const offscreen = document.createElement("canvas");
      offscreen.width = this.webcamCanvas.width;
      offscreen.height = this.webcamCanvas.height;
      const offCtx = offscreen.getContext("2d");
      offCtx.drawImage(this.webcamVideo, 0, 0);

      const b64 = offscreen.toDataURL("image/jpeg", 0.7);

      const t0 = performance.now();
      try {
        const selectedModel = this.camModelSelect ? this.camModelSelect.value : "final_classroom_model.pt";
        const res = await this.fetchApi("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: selectedModel,
            conf: 0.30,
            image_base64: b64
          })
        });
        if (!res.ok) throw new Error("Prediction status " + res.status);
        const d = await res.json();
        const t1 = performance.now();

        // Draw video frame to display canvas
        this.webcamCtx.drawImage(this.webcamVideo, 0, 0);

        let boxColor = "#22c55e";
        if (selectedModel.includes("optimized")) boxColor = "#a855f7";
        else if (selectedModel.includes("baseline")) boxColor = "#f59e0b";

        // Draw detected head boxes
        (d.detections || []).forEach((box) => {
          this.webcamCtx.strokeStyle = boxColor;
          this.webcamCtx.lineWidth = 2.5;
          this.webcamCtx.strokeRect(box.xmin, box.ymin, box.xmax - box.xmin, box.ymax - box.ymin);

          this.webcamCtx.fillStyle = boxColor;
          this.webcamCtx.fillRect(box.xmin, Math.max(0, box.ymin - 18), 75, 18);
          this.webcamCtx.fillStyle = "#ffffff";
          this.webcamCtx.font = "bold 11px sans-serif";
          this.webcamCtx.fillText(`head ${box.confidence}`, box.xmin + 4, Math.max(12, box.ymin - 4));
        });

        // Update stats
        const dt = (t1 - this.camLastTime) / 1000.0;
        this.camFps = 0.9 * this.camFps + 0.1 * (1.0 / Math.max(0.001, dt));
        this.camLastTime = t1;

        this.camFpsText.textContent = `${this.camFps.toFixed(1)} FPS`;
        this.camCountText.textContent = d.head_count || 0;
        this.camLatencyText.textContent = `${d.latency_ms || Math.round(t1 - t0)} ms`;
      } catch (e) {
        console.error(e);
      } finally {
        this.camProcessing = false;
      }
    }

    requestAnimationFrame(() => this.cameraLoop());
  }

  // ==========================================
  // TAB 4: BENCHMARK GALLERY
  // ==========================================

  async loadBenchmarkGallery() {
    try {
      const res = await this.fetchApi("/api/comparison_samples");
      if (!res.ok) return;
      const data = await res.json();
      const container = document.getElementById("comparisonGallery");
      container.innerHTML = "";

      (data.samples || []).forEach((s) => {
        const card = document.createElement("div");
        card.className = "comparison-card";
        const img = document.createElement("img");
        img.src = this.imageUrl(s.url);
        img.alt = s.stem;
        img.loading = "lazy";
        card.appendChild(img);
        container.appendChild(card);
      });
    } catch (e) {
      console.error(e);
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  window.unifiedApp = new UnifiedApp();
});
