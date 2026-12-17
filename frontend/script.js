document.addEventListener('DOMContentLoaded', () => {
    const runBtn = document.getElementById('run-btn');
    const processStream = document.getElementById('process-stream');
    const resultsSection = document.getElementById('results-section');

    // ── Subway Surfers loading overlay ──────────────────────────
    // Portrait (9:16) gameplay video hosted on YouTube. The video is only
    // loaded when the overlay is shown, so nothing is fetched on page load.
    const subwayOverlay = document.getElementById('subway-overlay');
    const subwayVideo = document.getElementById('subway-overlay-video');
    const subwayCloseBtn = document.getElementById('subway-overlay-close');
    const SUBWAY_VIDEO_ID = 'QPW3XwBoQlw';
    const SUBWAY_VIDEO_SRC = `https://www.youtube-nocookie.com/embed/${SUBWAY_VIDEO_ID}?autoplay=1&mute=1&loop=1&playlist=${SUBWAY_VIDEO_ID}&controls=0&fs=0&modestbranding=1&playsinline=1&rel=0&iv_load_policy=3&disablekb=1`;
    // YouTube always flashes its title, centre controls and logo for the first
    // few seconds of an embed, even with controls=0. Keep the gameplay
    // thumbnail on top until those have faded, then reveal the clean video.
    const SUBWAY_CHROME_FADE_MS = 6000;
    let subwayRevealTimer = null;

    function showSubwayOverlay() {
        if (!subwayOverlay || !subwayVideo) return;
        window.clearTimeout(subwayRevealTimer);
        subwayOverlay.classList.remove('is-video-ready');
        subwayVideo.src = SUBWAY_VIDEO_SRC;
        subwayOverlay.hidden = false;
        document.body.classList.add('overlay-open');
        if (subwayCloseBtn) subwayCloseBtn.focus({ preventScroll: true });
        subwayRevealTimer = window.setTimeout(() => {
            subwayOverlay.classList.add('is-video-ready');
        }, SUBWAY_CHROME_FADE_MS);
    }

    function hideSubwayOverlay(restoreFocus = false) {
        window.clearTimeout(subwayRevealTimer);
        if (subwayOverlay) {
            subwayOverlay.hidden = true;
            subwayOverlay.classList.remove('is-video-ready');
        }
        // Unload the player so the video stops as soon as the overlay closes.
        if (subwayVideo) subwayVideo.src = 'about:blank';
        document.body.classList.remove('overlay-open');
        if (restoreFocus && runBtn && !runBtn.disabled) {
            runBtn.focus({ preventScroll: true });
        }
    }

    if (subwayCloseBtn) {
        subwayCloseBtn.addEventListener('click', () => hideSubwayOverlay(true));
    }
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && subwayOverlay && !subwayOverlay.hidden) {
            hideSubwayOverlay(true);
        }
    });
    // ────────────────────────────────────────────────────────────

    // ── Image upload ────────────────────────────────────────────
    const uploadZone = document.getElementById('image-upload');
    const fileInput = document.getElementById('image-file-input');
    const placeholder = document.getElementById('image-placeholder');
    const previewWrap = document.getElementById('image-preview-wrap');
    const previewImg = document.getElementById('image-preview');
    const removeBtn = document.getElementById('image-remove-btn');

    // Mobile elements
    const mobileImgBtn = document.getElementById('mobile-img-btn');
    const mobileFilename = document.getElementById('mobile-filename');
    const mobileRemoveBtn = document.getElementById('mobile-remove-btn');

    function loadImageFile(file) {
        if (!file || !file.type.startsWith('image/')) return;
        const reader = new FileReader();
        reader.onload = (e) => {
            // Desktop update
            previewImg.src = e.target.result;
            placeholder.hidden = true;
            previewWrap.hidden = false;

            // Mobile update
            if (mobileFilename) mobileFilename.textContent = file.name;
            if (mobileRemoveBtn) mobileRemoveBtn.hidden = false;
        };
        reader.readAsDataURL(file);
    }

    function resetImageUpload() {
        // Desktop reset
        previewImg.src = '';
        fileInput.value = '';
        previewWrap.hidden = true;
        placeholder.hidden = false;

        // Mobile reset
        if (mobileFilename) mobileFilename.textContent = 'Choose image…';
        if (mobileRemoveBtn) mobileRemoveBtn.hidden = true;
    }

    // Click anywhere on the zone to open file picker
    uploadZone.addEventListener('click', (e) => {
        if (e.target === removeBtn) return; // handled below
        fileInput.click();
    });

    // Keyboard access for the zone
    uploadZone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            fileInput.click();
        }
    });

    // Mobile button trigger
    if (mobileImgBtn) {
        mobileImgBtn.addEventListener('click', () => {
            fileInput.click();
        });
    }

    fileInput.addEventListener('change', () => {
        loadImageFile(fileInput.files[0]);
    });

    // Remove / reset
    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetImageUpload();
    });

    if (mobileRemoveBtn) {
        mobileRemoveBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            resetImageUpload();
        });
    }

    // Drag-and-drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('drag-over');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
        const file = e.dataTransfer.files[0];
        loadImageFile(file);
    });
    // ────────────────────────────────────────────────────────────

    const streamSteps = [
        { text: "CHECKING LLM BACKEND...", status: "OK", delay: 500 },
        { text: "PRE-PROCESSING INPUT...", status: "OK", delay: 500 },
        { text: "RUNNING EARLY PREDICTOR...", status: "OK", delay: 1000 },
        { text: "FETCHING EVIDENCE...", status: "OK", delay: 1000 },
        { text: "SEARCHING FOR SIMILAR IMAGES...", status: "OK", delay: 1000 },
        { text: "DEBATING...", status: "OK", delay: 1000 },
        { text: "SYNTHESIZING RESULTS...", status: "OK", delay: 1000 },
        { text: "OUTPUTTING PREDICTION...", status: "OK", delay: 100 }
    ];

    function getCurrentTime() {
        const now = new Date();
        const hours = String(now.getHours()).padStart(2, '0');
        const minutes = String(now.getMinutes()).padStart(2, '0');
        const seconds = String(now.getSeconds()).padStart(2, '0');
        return `${hours}:${minutes}:${seconds}`;
    }

    // Backend step names are ALL CAPS; the log shows sentence case.
    const stepLabels = {
        "CHECKING LLM BACKEND...": "Checking LLM backend",
        "PRE-PROCESSING INPUT...": "Pre-processing input",
        "RUNNING EARLY PREDICTOR...": "Running early predictor",
        "FETCHING EVIDENCE...": "Fetching evidence",
        "SEARCHING FOR SIMILAR IMAGES...": "Searching for similar images",
        "DEBATING...": "Debating",
        "SYNTHESIZING RESULTS...": "Synthesizing results",
        "OUTPUTTING PREDICTION...": "Outputting prediction"
    };

    function displayLabel(text) {
        if (stepLabels[text]) return stepLabels[text];
        const trimmed = String(text).replace(/\.{3}$/, '').trim();
        const lower = trimmed.toLowerCase();
        return lower.charAt(0).toUpperCase() + lower.slice(1);
    }

    function createLogLine(text, status, isFinal = false, rawText = false) {
        const line = document.createElement('div');
        line.className = 'log-line';

        const timeSpan = document.createElement('span');
        timeSpan.className = 'log-time';
        timeSpan.textContent = `[${getCurrentTime()}]`;

        const textSpan = document.createElement('span');
        textSpan.className = 'log-text';
        textSpan.textContent = rawText ? text : displayLabel(text);

        const statusSpan = document.createElement('span');
        setStatus(statusSpan, isFinal ? status : 'IN PROGRESS');

        line.appendChild(timeSpan);
        line.appendChild(textSpan);
        line.appendChild(statusSpan);

        return line;
    }

    function setStatus(statusEl, status) {
        const statusClass = (status === 'OK' || status === 'SKIPPED') ? 'log-status--ok'
            : status === 'IN PROGRESS' ? 'log-status--in-progress'
                : 'log-status--fail';

        statusEl.className = `log-status ${statusClass}`;
        statusEl.textContent = '';

        const dot = document.createElement('span');
        dot.className = 'log-status-dot';
        statusEl.appendChild(dot);
        statusEl.appendChild(document.createTextNode(status));
    }

    function createPendingLine(text) {
        const line = document.createElement('div');
        line.className = 'log-line is-pending';

        const timeSpan = document.createElement('span');
        timeSpan.className = 'log-time';
        timeSpan.textContent = '[--:--:--]';

        const textSpan = document.createElement('span');
        textSpan.className = 'log-text';
        textSpan.textContent = displayLabel(text);

        const statusSpan = document.createElement('span');
        statusSpan.className = 'log-status';

        line.appendChild(timeSpan);
        line.appendChild(textSpan);
        line.appendChild(statusSpan);

        return line;
    }

    async function simulateProcess() {
        // Get input text
        const textInput = document.getElementById('text-input').value;
        
        // Get image if it exists and is visible
        const previewWrap = document.getElementById('image-preview-wrap');
        const imageInput = (!previewWrap.hidden) ? document.getElementById('image-preview').src : null;

        // Reset state
        runBtn.disabled = true;
        runBtn.style.opacity = '0.5';
        runBtn.textContent = 'ANALYZING...';
        processStream.innerHTML = '';
        resultsSection.classList.remove('visible');
        resultsSection.classList.add('hidden');

        // Cover the page with the Subway Surfers overlay while the pipeline runs.
        showSubwayOverlay();

        const confFillReset = document.getElementById('confidence-bar-fill');
        if (confFillReset) {
            confFillReset.className = 'confidence-bar-fill';
            confFillReset.style.width = '0%';
        }

        // Draw initial pending steps
        const linesMap = {};
        streamSteps.forEach(step => {
            const line = createPendingLine(step.text);
            processStream.appendChild(line);
            linesMap[step.text] = line;
        });

        let responseData = null;
        let errorMessage = null;

        try {
            // Start the fetch request to the Python backend
            const response = await fetch('http://127.0.0.1:5000/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: textInput, image: imageInput })
            });

            if (!response.ok) {
                console.error("Backend error", response.statusText);
            } else {
                const reader = response.body.getReader();
                const decoder = new TextDecoder("utf-8");
                let buffer = "";

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });
                    const parts = buffer.split("\n");
                    
                    buffer = parts.pop();
                    
                    for (const part of parts) {
                        if (!part.trim()) continue;
                        try {
                            const parsed = JSON.parse(part);
                            if (parsed.type === "status") {
                                const stepText = parsed.step;
                                const status = parsed.status;
                                let targetLine = linesMap[stepText];
                                
                                if (targetLine) {
                                    if (status === "IN PROGRESS") {
                                        const newLine = createLogLine(stepText, status, false);
                                        targetLine.replaceWith(newLine);
                                        linesMap[stepText] = newLine;
                                    } else {
                                        // Final status (OK, FAIL, SKIPPED)
                                        let statusEl = targetLine.querySelector('.log-status');
                                        if (!statusEl) {
                                            // Fallback if IN PROGRESS was skipped
                                            const newLine = createLogLine(stepText, status, true);
                                            targetLine.replaceWith(newLine);
                                            linesMap[stepText] = newLine;
                                            statusEl = newLine.querySelector('.log-status');
                                        }
                                        
                                        if (statusEl) {
                                            setStatus(statusEl, status);
                                        }
                                    }
                                }
                            } else if (parsed.type === "result") {
                                responseData = parsed.data;
                            } else if (parsed.type === "error") {
                                errorMessage = parsed.message || "Unknown pipeline error";
                            }
                        } catch(e) {
                            console.error("Error parsing NDJSON chunk:", e, part);
                        }
                    }
                }
            }
        } catch(err) {
            console.error('Error fetching from backend:', err);
        }

        // Update DOM with backend data if successful
        if (responseData && !responseData.error) {
            const verdictText = document.getElementById('verdict-text');
            verdictText.innerHTML = responseData.verdict.replace(' ', '<br>');
            verdictText.className = 'verdict-text ' + responseData.color_class;

            const confEl = document.getElementById('confidence-score');
            confEl.textContent = responseData.confidence;
            const confValue = parseFloat(responseData.confidence);
            const confClass =
                confValue < 50 ? 'conf-low' :
                confValue < 70 ? 'conf-mid' :
                                'conf-high';
            confEl.className = 'confidence-score ' + confClass;

            // Confidence bar: same band colour as the numeral
            const confFill = document.getElementById('confidence-bar-fill');
            const confBar = document.getElementById('confidence-bar');
            if (confFill) {
                confFill.className = 'confidence-bar-fill ' + confClass;
                const confPct = Math.max(0, Math.min(100, isNaN(confValue) ? 0 : confValue));
                // Force a reflow so the fill animates from zero on every run.
                void confFill.offsetWidth;
                confFill.style.width = confPct + '%';
                if (confBar) confBar.setAttribute('aria-valuenow', String(Math.round(confPct)));
            }
            // Helper for HTML escaping and markdown bold conversion
            const formatMarkdownText = (text) => {
                if (!text) return '';
                let formatted = String(text)
                    .replace(/&/g, "&amp;")
                    .replace(/</g, "&lt;")
                    .replace(/>/g, "&gt;");
                
                // Convert **text**, __text__, [bold]text[/bold], [b]text[/b], <b>text</b> into <strong>text</strong>
                formatted = formatted.replace(/\*\*([\s\S]*?)\*\*/g, '<strong>$1</strong>');
                formatted = formatted.replace(/__([\s\S]*?)__/g, '<strong>$1</strong>');
                formatted = formatted.replace(/\[bold\]([\s\S]*?)\[\/bold\]/gi, '<strong>$1</strong>');
                formatted = formatted.replace(/\[b\]([\s\S]*?)\[\/b\]/gi, '<strong>$1</strong>');
                formatted = formatted.replace(/&lt;b&gt;([\s\S]*?)&lt;\/b&gt;/gi, '<strong>$1</strong>');
                formatted = formatted.replace(/&lt;strong&gt;([\s\S]*?)&lt;\/strong&gt;/gi, '<strong>$1</strong>');
                return formatted;
            };

            const justificationEl = document.getElementById('justification-text');
            if (justificationEl) {
                justificationEl.innerHTML = formatMarkdownText(responseData.justification);
            }

            // Update key facts
            const keyFactsList = document.getElementById('key-facts-list');
            keyFactsList.innerHTML = '';
            responseData.key_facts.forEach(fact => {
                const li = document.createElement('li');
                let formattedFact = formatMarkdownText(fact);
                // Simple parsing for bold colon parts if they exist (e.g., "Location:") and weren't already bolded
                if (!formattedFact.includes('<strong>')) {
                    const splitIndex = formattedFact.indexOf(':');
                    if (splitIndex !== -1) {
                        formattedFact = `<strong>${formattedFact.substring(0, splitIndex + 1)}</strong>${formattedFact.substring(splitIndex + 1)}`;
                    }
                }
                li.innerHTML = formattedFact;
                keyFactsList.appendChild(li);
            });

            // Update Links
            const linksList = document.getElementById('links-list');
            linksList.innerHTML = '';
            const links = (responseData.links && responseData.links.length > 0)
                ? responseData.links
                : [];

            if (links.length === 0) {
                linksList.innerHTML = `
                    <div class="link-item">
                        <div class="link-number">--</div>
                        <div class="link-details">
                            <span class="link-source">NO EXTERNAL LINKS</span>
                            <span class="link-title" style="opacity: 0.6;">No verified news links found for this query.</span>
                        </div>
                    </div>
                `;
            } else {
                links.forEach((link, index) => {
                    const numStr = String(index + 1).padStart(2, '0');
                    let sourceStr = "NEWS OUTLET";
                    let titleStr = "Article Link";
                    let urlStr = "#";

                    if (typeof link === 'string') {
                        urlStr = link;
                        titleStr = link;
                        try {
                            sourceStr = new URL(link).hostname.replace('www.', '').toUpperCase();
                        } catch(e) {
                            sourceStr = "EXTERNAL SOURCE";
                        }
                    } else if (typeof link === 'object' && link !== null) {
                        sourceStr = link.source || link.domain || "EXTERNAL SOURCE";
                        titleStr = link.title || link.headline || link.url || "Article Link";
                        urlStr = link.url || link.link || "#";

                        if (sourceStr.startsWith('HTTP://') || sourceStr.startsWith('HTTPS://')) {
                            try {
                                sourceStr = new URL(sourceStr).hostname.replace('www.', '').toUpperCase();
                            } catch(e) {}
                        }
                    }

                    const linkItem = document.createElement('div');
                    linkItem.className = 'link-item';
                    if (urlStr && urlStr !== '#') {
                        linkItem.addEventListener('click', () => {
                            window.open(urlStr, '_blank', 'noopener,noreferrer');
                        });
                    }

                    const numDiv = document.createElement('div');
                    numDiv.className = 'link-number';
                    numDiv.textContent = numStr;

                    const detailsDiv = document.createElement('div');
                    detailsDiv.className = 'link-details';

                    const sourceSpan = document.createElement('span');
                    sourceSpan.className = 'link-source';
                    sourceSpan.textContent = sourceStr;

                    const titleLink = document.createElement('a');
                    titleLink.href = urlStr;
                    titleLink.target = '_blank';
                    titleLink.rel = 'noopener noreferrer';
                    titleLink.className = 'link-title';
                    titleLink.textContent = titleStr;
                    titleLink.addEventListener('click', (e) => e.stopPropagation());

                    detailsDiv.appendChild(sourceSpan);
                    detailsDiv.appendChild(titleLink);
                    linkItem.appendChild(numDiv);
                    linkItem.appendChild(detailsDiv);

                    linksList.appendChild(linkItem);
                });
            }

            // Update Reasoning
            const reasoningText = document.getElementById('reasoning-text');
            if (reasoningText) {
                let rawReasoning = responseData.reasoning || '';
                
                // Format markdown bold first
                let formattedReasoning = formatMarkdownText(rawReasoning);
                    
                // Format "STEP X" or "STEP X — SOMETHING" as headers
                formattedReasoning = formattedReasoning.replace(/(STEP\s+\d+[^:\n]*?)(?::\s*|\n|$)/gi, function(match, p1) {
                    return `<h4 style="margin-top: 18px; margin-bottom: 6px; font-size: 0.95rem; color: var(--text-primary); font-weight: 600; border-bottom: 1px solid var(--border-light); padding-bottom: 4px;">${p1}</h4>`;
                });
                
                // Format markdown lists (* or -)
                let lines = formattedReasoning.split('\n');
                let processedLines = [];
                let inList = false;
                for (let i = 0; i < lines.length; i++) {
                    let line = lines[i];
                    let match = line.match(/^[ \t]*[\*\-][ \t]+(.*)/);
                    if (match) {
                        if (!inList) {
                            processedLines.push('<ul style="margin-top: 8px; margin-bottom: 12px; padding-left: 20px;">');
                            inList = true;
                        }
                        processedLines.push(`<li style="margin-bottom: 6px;">${match[1]}</li>`);
                    } else {
                        if (inList) {
                            processedLines.push('</ul>');
                            inList = false;
                        }
                        processedLines.push(line);
                    }
                }
                if (inList) {
                    processedLines.push('</ul>');
                }
                
                formattedReasoning = processedLines.join('\n');
                
                // Convert remaining newlines to <br> to preserve paragraphs
                formattedReasoning = formattedReasoning.replace(/\n/g, '<br>');
                
                // Clean up stray <br> tags around HTML blocks
                formattedReasoning = formattedReasoning.replace(/<\/h4><br>/g, '</h4>');
                formattedReasoning = formattedReasoning.replace(/<ul[^>]*><br>/g, function(m) { return m.replace('<br>', ''); });
                formattedReasoning = formattedReasoning.replace(/<\/li><br>/g, '</li>');
                formattedReasoning = formattedReasoning.replace(/<\/ul><br>/g, '</ul>');
                formattedReasoning = formattedReasoning.replace(/<br><ul/g, '<ul');
                
                reasoningText.innerHTML = formattedReasoning;
                // Reset accordion state on each new result
                const body = document.getElementById('reasoning-body');
                const toggle = document.getElementById('reasoning-toggle');
                if (body && toggle) {
                    body.classList.remove('open');
                    toggle.setAttribute('aria-expanded', 'false');
                }
            }
        }

        // Finish process
        runBtn.disabled = false;
        runBtn.style.opacity = '1';
        runBtn.textContent = 'RUN NEWS DETECTION';

        // Reveal results only when the backend actually produced a verdict.
        // On failure, keep the (placeholder) verdict card hidden and show the
        // real error in the process stream instead.
        if (responseData && !responseData.error) {
            resultsSection.classList.remove('hidden');
            resultsSection.classList.add('visible');
        } else {
            resultsSection.classList.add('hidden');
            resultsSection.classList.remove('visible');

            const failureText = errorMessage
                || (responseData && responseData.error)
                || 'No verdict returned. Check the server log for details.';
            const errLine = createLogLine(`ANALYSIS FAILED: ${failureText}`, 'FAIL', true, true);
            processStream.appendChild(errLine);
        }
    }

    runBtn.addEventListener('click', async () => {
        try {
            await simulateProcess();
        } finally {
            // The pipeline has finished (success or failure): close the overlay.
            hideSubwayOverlay(true);
        }
    });

    // Reasoning accordion toggle
    const reasoningToggle = document.getElementById('reasoning-toggle');
    const reasoningBody = document.getElementById('reasoning-body');
    if (reasoningToggle && reasoningBody) {
        reasoningToggle.addEventListener('click', () => {
            const isOpen = reasoningBody.classList.toggle('open');
            reasoningToggle.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
        });
    }
});
