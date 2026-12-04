(function () {
    'use strict';

    // =========================================================================
    // 1. STATE & REFERENCES
    // =========================================================================
    const state = {
        activeTab: 'predictor',
        sidebarCollapsed: false,
        mobileDrawerOpen: false,
        analyticsLoaded: false,
        apartmentsList: [],
        lastValuation: null,
        savedValuations: [],
        stampRate: 0.07,
        mapLens: 'buyer',
        mapStats: null,
        radiusItems: [],
        radiusSortAsc: true
    };

    const sidebar = document.getElementById('app-sidebar');
    const backdrop = document.getElementById('sidebar-backdrop');
    const mobileMenuBtn = document.getElementById('mobile-menu-btn');
    const mobileCloseBtn = document.getElementById('mobile-drawer-close');
    const collapseBtn = document.getElementById('sidebar-collapse-btn');
    const mobileActiveLabel = document.getElementById('mobile-active-label');

    const TAB_TITLES = {
        predictor: 'Price Predictor',
        analytics: 'Market Insights',
        recommender: 'Home Finder'
    };

    const PLOTLY_CONFIG = {
        responsive: true,
        displayModeBar: false
    };

    // =========================================================================
    // 2. UTILITIES & TOASTS
    // =========================================================================
    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function showToast(message, tone = 'indigo') {
        const container = document.getElementById('toast-container');
        if (!container) return;

        const styles = {
            indigo: 'border-indigo-400/40 text-indigo-100 bg-slate-900/95',
            emerald: 'border-emerald-400/40 text-emerald-100 bg-slate-900/95',
            cyan: 'border-cyan-400/40 text-cyan-100 bg-slate-900/95',
            rose: 'border-rose-400/40 text-rose-100 bg-slate-900/95'
        };
        const dots = {
            indigo: 'bg-indigo-400',
            emerald: 'bg-emerald-400',
            cyan: 'bg-cyan-400',
            rose: 'bg-rose-400'
        };

        const el = document.createElement('div');
        el.className = `toast-item pointer-events-auto flex items-center gap-2.5 px-4 py-2.5 rounded-xl border shadow-2xl text-xs font-medium backdrop-blur-xl ${styles[tone] || styles.indigo}`;
        el.innerHTML = `<span class="w-2 h-2 rounded-full ${dots[tone] || dots.indigo} shrink-0"></span><span>${escapeHtml(message)}</span>`;
        container.appendChild(el);

        setTimeout(() => {
            el.style.opacity = '0';
            el.style.transform = 'translateY(8px)';
            el.style.transition = 'all 240ms ease';
            setTimeout(() => el.remove(), 250);
        }, 2800);
    }

    function copyText(text) {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
        }
        fallbackCopy(text);
        return Promise.resolve();
    }

    function fallbackCopy(text) {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy'); } catch (_) { /* ignore */ }
        ta.remove();
    }

    function formatINRShort(amount) {
        if (!Number.isFinite(amount) || amount <= 0) return '—';
        if (amount >= 10000000) return `₹${(amount / 10000000).toFixed(2)} Cr`;
        if (amount >= 100000) return `₹${(amount / 100000).toFixed(2)} L`;
        return `₹${Math.round(amount).toLocaleString('en-IN')}`;
    }

    // =========================================================================
    // 3. INTERACTIVE SIDEBAR (DESKTOP COLLAPSE + MOBILE DRAWER + SWIPE)
    // =========================================================================
    function setDesktopCollapsed(collapsed) {
        state.sidebarCollapsed = collapsed;
        sidebar.classList.toggle('sidebar-collapsed', collapsed);
        try {
            localStorage.setItem('gurgaon_estates_sidebar', collapsed ? '1' : '0');
        } catch (_) { /* ignore */ }
        setTimeout(resizePlotlyCharts, 340);
    }

    function setMobileDrawer(open) {
        state.mobileDrawerOpen = open;
        if (open) {
            sidebar.classList.remove('-translate-x-full');
            backdrop.classList.remove('opacity-0', 'pointer-events-none');
            mobileMenuBtn.classList.add('hamburger-open');
            mobileMenuBtn.setAttribute('aria-expanded', 'true');
        } else {
            sidebar.classList.add('-translate-x-full');
            backdrop.classList.add('opacity-0', 'pointer-events-none');
            mobileMenuBtn.classList.remove('hamburger-open');
            mobileMenuBtn.setAttribute('aria-expanded', 'false');
        }
    }

    if (collapseBtn) collapseBtn.addEventListener('click', () => setDesktopCollapsed(!state.sidebarCollapsed));
    if (mobileMenuBtn) mobileMenuBtn.addEventListener('click', () => setMobileDrawer(!state.mobileDrawerOpen));
    if (mobileCloseBtn) mobileCloseBtn.addEventListener('click', () => setMobileDrawer(false));
    if (backdrop) backdrop.addEventListener('click', () => setMobileDrawer(false));

    let touchStartX = null;
    sidebar.addEventListener('touchstart', (e) => {
        if (window.innerWidth < 1024 && e.touches.length === 1) touchStartX = e.touches[0].clientX;
    }, { passive: true });
    sidebar.addEventListener('touchend', (e) => {
        if (touchStartX !== null && e.changedTouches.length === 1) {
            if (e.changedTouches[0].clientX - touchStartX < -55) setMobileDrawer(false);
        }
        touchStartX = null;
    }, { passive: true });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && state.mobileDrawerOpen) setMobileDrawer(false);
    });

    try {
        if (localStorage.getItem('gurgaon_estates_sidebar') === '1' && window.innerWidth >= 1024) {
            sidebar.classList.add('sidebar-collapsed');
            state.sidebarCollapsed = true;
        }
    } catch (_) { /* ignore */ }

    // =========================================================================
    // 4. TAB SWITCHING & PLOTLY RESIZING
    // =========================================================================
    function switchTab(tabName) {
        if (!TAB_TITLES[tabName]) return;
        state.activeTab = tabName;

        ['predictor', 'analytics', 'recommender'].forEach((name) => {
            const sec = document.getElementById(`${name}-section`);
            const btn = document.getElementById(`tab-${name}`);
            const isActive = name === tabName;
            if (sec) {
                sec.classList.toggle('hidden-section', !isActive);
                if (isActive) {
                    sec.classList.remove('section-enter');
                    void sec.offsetWidth;
                    sec.classList.add('section-enter');
                }
            }
            if (btn) {
                btn.classList.toggle('is-active', isActive);
                btn.classList.toggle('text-slate-400', !isActive);
                btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
            }
        });

        document.querySelectorAll('[data-mobile-tab]').forEach((btn) => {
            const active = btn.getAttribute('data-mobile-tab') === tabName;
            btn.classList.toggle('text-indigo-400', active);
            btn.classList.toggle('bg-indigo-500/15', active);
            btn.classList.toggle('text-slate-400', !active);
        });
        if (mobileActiveLabel) mobileActiveLabel.textContent = TAB_TITLES[tabName];

        if (window.innerWidth < 1024) setMobileDrawer(false);

        if (tabName === 'analytics') {
            if (!state.analyticsLoaded) {
                loadAllAnalytics();
            } else {
                setTimeout(resizePlotlyCharts, 140);
            }
        }
    }
    window.switchTab = switchTab;

    document.querySelectorAll('[data-tab]').forEach((btn) => {
        btn.addEventListener('click', () => switchTab(btn.getAttribute('data-tab')));
    });
    document.querySelectorAll('[data-mobile-tab]').forEach((btn) => {
        btn.addEventListener('click', () => switchTab(btn.getAttribute('data-mobile-tab')));
    });

    function resizePlotlyCharts() {
        if (state.activeTab !== 'analytics') return;
        ['plot-geomap', 'plot-scatter', 'plot-pie', 'plot-boxplot'].forEach((id) => {
            const el = document.getElementById(id);
            if (el && el.data) Plotly.Plots.resize(el);
        });
    }

    window.addEventListener('resize', () => {
        if (window.innerWidth >= 1024 && state.mobileDrawerOpen) setMobileDrawer(false);
        resizePlotlyCharts();
    });

    // =========================================================================
    // 5. LOAD OPTIONS FROM FLASK BACKEND
    // =========================================================================
    function populateSelect(id, values, labelFormatter) {
        const select = document.getElementById(id);
        if (!select || !Array.isArray(values)) return;
        select.innerHTML = '';
        values.forEach((val) => {
            const option = document.createElement('option');
            option.value = val;
            option.textContent = labelFormatter ? labelFormatter(val) : String(val);
            select.appendChild(option);
        });
    }

    function formatFurnishingLabel(val) {
        const num = Number(val);
        if (num === 0) return 'Unfurnished';
        if (num === 1) return 'Semi-Furnished';
        if (num === 2) return 'Fully Furnished';
        return String(val);
    }

    async function loadOptions() {
        try {
            const response = await fetch('/api/options');
            if (!response.ok) throw new Error('Unable to load property options');
            const data = await response.json();

            populateSelect('p_sector', data.sectors);
            populateSelect('p_bed', data.bedrooms);
            populateSelect('p_bath', data.bathrooms);
            populateSelect('p_balc', data.balconies);
            populateSelect('p_age', data.property_age);
            populateSelect('p_furnish', data.furnishing_type, formatFurnishingLabel);
            populateSelect('p_luxury', data.luxury_category);
            populateSelect('p_floor', data.floor_category);

            populateSelect('plot-pie-select', data.analytics_sectors);
            populateSelect('r_location', data.locations);
            populateSelect('r_apartment', data.apartments);

            state.apartmentsList = Array.isArray(data.apartments) ? data.apartments : [];

            const coverageEl = document.getElementById('market-coverage-text');
            if (coverageEl && Array.isArray(data.sectors)) {
                coverageEl.textContent = `Tracking ${data.sectors.length} Gurgaon sectors & ${state.apartmentsList.length} residential societies.`;
            }
        } catch (err) {
            console.error('Options load error:', err);
            showToast('Could not load Gurgaon listings. Please refresh once the server is running.', 'rose');
        }
    }

    // =========================================================================
    // 6. INTERACTIVE PREDICTOR CONTROLS + EMI & COMPARISON TOOLKIT
    // =========================================================================
    // Sync segmented pill buttons with hidden selects
    document.querySelectorAll('[data-sync-select]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const targetId = btn.getAttribute('data-sync-select');
            const val = btn.getAttribute('data-sync-value');
            const select = document.getElementById(targetId);
            if (select) select.value = val;

            document.querySelectorAll(`[data-sync-select="${targetId}"]`).forEach((sibling) => {
                const active = sibling === btn;
                sibling.classList.toggle('is-selected', active);
                sibling.classList.toggle('text-slate-400', !active);
            });
        });
    });

    // Area slider & preset chips sync
    const areaSlider = document.getElementById('p_area_slider');
    const areaInput = document.getElementById('p_area');
    if (areaSlider && areaInput) {
        areaSlider.addEventListener('input', () => { areaInput.value = areaSlider.value; });
        areaInput.addEventListener('input', () => {
            const v = parseFloat(areaInput.value);
            if (Number.isFinite(v) && v >= 400 && v <= 6000) areaSlider.value = v;
        });
    }
    document.querySelectorAll('[data-area-preset]').forEach((chip) => {
        chip.addEventListener('click', () => {
            const val = chip.getAttribute('data-area-preset');
            if (areaInput) areaInput.value = val;
            if (areaSlider) areaSlider.value = val;
        });
    });

    // EMI & Stamp Duty Calculator
    function updateEmiReadout() {
        if (!state.lastValuation) return;
        const priceINR = state.lastValuation.mid * 10000000;
        const dpPct = Number(document.getElementById('emi-dp-slider').value) || 20;
        const annualRate = Number(document.getElementById('emi-rate-slider').value) || 8.5;
        const years = Number(document.getElementById('emi-tenure-slider').value) || 20;

        document.getElementById('emi-dp-label').textContent = `${dpPct}%`;
        document.getElementById('emi-rate-label').textContent = `${annualRate.toFixed(1)}%`;
        document.getElementById('emi-tenure-label').textContent = `${years} yrs`;

        const downPayment = priceINR * (dpPct / 100);
        const principal = Math.max(0, priceINR - downPayment);
        const r = annualRate / 12 / 100;
        const n = years * 12;
        const emi = r > 0 ? (principal * r * Math.pow(1 + r, n)) / (Math.pow(1 + r, n) - 1) : principal / n;
        const stampDuty = priceINR * state.stampRate;

        state.lastValuation.emi = emi;
        document.getElementById('emi-headline').textContent = `${formatINRShort(emi)}/mo`;
        document.getElementById('stamp-duty-headline').textContent = formatINRShort(stampDuty);
        document.getElementById('emi-breakdown-line').textContent = `Loan: ${formatINRShort(principal)} • Down Payment: ${formatINRShort(downPayment)}`;
    }

    ['emi-dp-slider', 'emi-rate-slider', 'emi-tenure-slider'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('input', updateEmiReadout);
    });

    document.querySelectorAll('[data-stamp-rate]').forEach((btn) => {
        btn.addEventListener('click', () => {
            state.stampRate = parseFloat(btn.getAttribute('data-stamp-rate')) || 0.07;
            document.querySelectorAll('[data-stamp-rate]').forEach((b) => {
                const active = b === btn;
                b.classList.toggle('is-selected', active);
                b.classList.toggle('text-slate-400', !active);
            });
            updateEmiReadout();
        });
    });

    const toggleEmiBtn = document.getElementById('toggle-emi-planner');
    if (toggleEmiBtn) {
        toggleEmiBtn.addEventListener('click', () => {
            const body = document.getElementById('emi-planner-body');
            const chevron = document.getElementById('emi-chevron');
            if (body) body.classList.toggle('hidden');
            if (chevron) chevron.classList.toggle('rotate-180');
        });
    }

    // Saved Valuations Comparison
    function renderSavedValuations() {
        const panel = document.getElementById('saved-valuations-panel');
        const grid = document.getElementById('saved-valuations-grid');
        const badge = document.getElementById('saved-count-badge');
        const count = state.savedValuations.length;

        if (badge) {
            badge.textContent = String(count);
            badge.classList.toggle('hidden', count === 0);
        }
        if (!panel || !grid) return;

        if (count === 0) {
            panel.classList.add('hidden');
            return;
        }
        panel.classList.remove('hidden');
        grid.innerHTML = '';

        state.savedValuations.forEach((item, idx) => {
            const card = document.createElement('div');
            card.className = 'stagger-item rounded-xl bg-slate-900/80 border border-slate-700/80 p-4 flex flex-col justify-between gap-3';
            card.innerHTML = `
                <div class="flex items-start justify-between gap-2">
                    <div>
                        <span class="text-[10px] font-semibold uppercase tracking-wider text-indigo-300">${escapeHtml(item.type)}</span>
                        <h4 class="text-sm font-bold text-white mt-0.5">${escapeHtml(item.sector)}</h4>
                    </div>
                    <button type="button" data-remove-saved="${idx}" aria-label="Remove saved estimate" class="text-slate-500 hover:text-rose-400 text-xs px-1.5 py-0.5">✕</button>
                </div>
                <div>
                    <p class="text-lg font-extrabold text-emerald-300">₹ ${item.low.toFixed(2)} – ${item.high.toFixed(2)} Cr</p>
                    <p class="text-xs text-slate-400 mt-0.5">${escapeHtml(item.bedrooms)} BHK • ${item.area.toLocaleString('en-IN')} sq.ft • ₹${item.ppsqft.toLocaleString('en-IN')}/sqft</p>
                </div>
                <div class="pt-2 border-t border-slate-800 flex justify-between text-[11px] text-slate-400">
                    <span>Est. EMI</span>
                    <span class="text-cyan-300 font-semibold">${formatINRShort(item.emi)}/mo</span>
                </div>
            `;
            grid.appendChild(card);
        });

        grid.querySelectorAll('[data-remove-saved]').forEach((btn) => {
            btn.addEventListener('click', () => {
                const i = Number(btn.getAttribute('data-remove-saved'));
                state.savedValuations.splice(i, 1);
                renderSavedValuations();
            });
        });
    }

    const saveValuationBtn = document.getElementById('save-valuation-btn');
    if (saveValuationBtn) {
        saveValuationBtn.addEventListener('click', () => {
            if (!state.lastValuation) return;
            if (state.savedValuations.length >= 4) {
                showToast('You can compare up to 4 saved properties at a time.', 'indigo');
                return;
            }
            state.savedValuations.push({ ...state.lastValuation });
            renderSavedValuations();
            showToast('Saved to your comparison shortlist.', 'emerald');
        });
    }

    const clearSavedBtn = document.getElementById('clear-saved-btn');
    if (clearSavedBtn) {
        clearSavedBtn.addEventListener('click', () => {
            state.savedValuations = [];
            renderSavedValuations();
            showToast('Comparison shortlist cleared.', 'indigo');
        });
    }

    const copyValuationBtn = document.getElementById('copy-valuation-btn');
    if (copyValuationBtn) {
        copyValuationBtn.addEventListener('click', () => {
            if (!state.lastValuation) return;
            const v = state.lastValuation;
            const summary = `Gurgaon Estates Valuation: ${v.bedrooms} BHK ${v.type} in ${v.sector} (${v.area.toLocaleString('en-IN')} sq.ft) — Estimated ₹${v.low.toFixed(2)}–₹${v.high.toFixed(2)} Cr (~₹${v.ppsqft.toLocaleString('en-IN')}/sqft, Est. EMI ${formatINRShort(v.emi)}/mo).`;
            copyText(summary).then(() => showToast('Valuation summary copied!', 'cyan'));
        });
    }

    const jumpSectorBtn = document.getElementById('jump-sector-insights-btn');
    if (jumpSectorBtn) {
        jumpSectorBtn.addEventListener('click', () => {
            const chosenSector = document.getElementById('p_sector').value;
            switchTab('analytics');
            const pieSelect = document.getElementById('plot-pie-select');
            if (pieSelect && Array.from(pieSelect.options).some((o) => o.value === chosenSector)) {
                pieSelect.value = chosenSector;
                loadPieChart();
                showToast(`Showing market insights for ${chosenSector}`, 'cyan');
            }
        });
    }

    // Submit Price Prediction -> POST /api/predict
    function animatePriceRange(el, low, high, duration = 480) {
        const startTime = performance.now();
        function step(now) {
            const t = Math.min((now - startTime) / duration, 1);
            const ease = 1 - Math.pow(1 - t, 3);
            el.textContent = `${(low * ease).toFixed(2)} – ${(high * ease).toFixed(2)}`;
            if (t < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
    }

    const predictForm = document.getElementById('predict-form');
    if (predictForm) {
        predictForm.addEventListener('submit', async (e) => {
            e.preventDefault();

            const btn = document.getElementById('predict-submit-btn');
            const btnText = document.getElementById('predict-text');
            const spinner = document.getElementById('predict-spinner');
            const resultBox = document.getElementById('prediction-result');
            const errorBox = document.getElementById('prediction-error');
            const errorText = document.getElementById('prediction-error-text');

            errorBox.classList.add('hidden');
            btn.disabled = true;
            btnText.textContent = 'Calculating...';
            spinner.classList.remove('hidden');

            const builtUpArea = parseFloat(document.getElementById('p_area').value);
            const payload = {
                property_type: document.getElementById('p_type').value,
                sector: document.getElementById('p_sector').value,
                bedrooms: parseFloat(document.getElementById('p_bed').value),
                bathroom: parseFloat(document.getElementById('p_bath').value),
                balcony: document.getElementById('p_balc').value,
                property_age: document.getElementById('p_age').value,
                built_up_area: builtUpArea,
                servant_room: parseFloat(document.getElementById('p_servant').value),
                store_room: parseFloat(document.getElementById('p_store').value),
                furnishing_type: parseFloat(document.getElementById('p_furnish').value),
                luxury_category: document.getElementById('p_luxury').value,
                floor_category: document.getElementById('p_floor').value
            };

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await response.json();

                if (!response.ok || data.status === 'error') {
                    throw new Error(data.message || 'Unable to calculate valuation right now.');
                }

                const low = Number(data.low);
                const high = Number(data.high);
                const mid = (low + high) / 2;
                const ppsqft = builtUpArea > 0 ? Math.round((mid * 10000000) / builtUpArea) : 0;

                state.lastValuation = {
                    low,
                    high,
                    mid,
                    ppsqft,
                    area: builtUpArea,
                    sector: payload.sector,
                    bedrooms: payload.bedrooms,
                    type: payload.property_type === 'house' ? 'Independent House' : 'Apartment',
                    emi: 0
                };

                resultBox.classList.remove('hidden');
                resultBox.classList.remove('section-enter');
                void resultBox.offsetWidth;
                resultBox.classList.add('section-enter');

                animatePriceRange(document.getElementById('price-output'), low, high);
                document.getElementById('result-ppsqft').textContent = ppsqft > 0 ? `₹${ppsqft.toLocaleString('en-IN')}/sqft` : '—';
                document.getElementById('result-midpoint').textContent = `₹${mid.toFixed(2)} Cr`;
                document.getElementById('price-meta-line').textContent = `${payload.bedrooms} BHK ${state.lastValuation.type} • ${builtUpArea.toLocaleString('en-IN')} sq.ft in ${payload.sector}`;

                const tier = mid >= 6 ? 'Ultra-Luxury' : mid >= 2.5 ? 'Premium' : 'Value Segment';
                document.getElementById('result-tier-badge').textContent = tier;

                const pct = Math.min(100, Math.max(5, ((mid - 0.5) / (12 - 0.5)) * 100));
                document.getElementById('result-position-bar').style.width = `${pct.toFixed(1)}%`;
                document.getElementById('result-position-label').textContent = `Fair Value ₹${mid.toFixed(2)} Cr (${tier})`;

                updateEmiReadout();
                showToast(`Valuation ready: ₹${low.toFixed(2)} – ₹${high.toFixed(2)} Cr`, 'emerald');
            } catch (err) {
                console.error('Valuation error:', err);
                errorText.textContent = err.message || 'Could not compute valuation. Please check your inputs.';
                errorBox.classList.remove('hidden');
            } finally {
                btn.disabled = false;
                btnText.textContent = 'Calculate Valuation';
                spinner.classList.add('hidden');
            }
        });
    }

    const resetPredictBtn = document.getElementById('reset-predict-btn');
    if (resetPredictBtn) {
        resetPredictBtn.addEventListener('click', () => {
            predictForm.reset();
            if (areaInput) areaInput.value = '1850';
            if (areaSlider) areaSlider.value = '1850';
            document.querySelectorAll('[data-sync-select="p_type"][data-sync-value="flat"]').forEach((b) => b.click());
            document.querySelectorAll('[data-sync-select="p_servant"][data-sync-value="0"]').forEach((b) => b.click());
            document.querySelectorAll('[data-sync-select="p_store"][data-sync-value="0"]').forEach((b) => b.click());
            document.getElementById('prediction-result').classList.add('hidden');
            document.getElementById('prediction-error').classList.add('hidden');
            showToast('Valuation form reset.', 'indigo');
        });
    }

    // =========================================================================
    // 7. MARKET INSIGHTS + AUTOMATIC PLAIN-ENGLISH GRAPH ANALYZER
    // =========================================================================
    function toggleLoader(loaderId, show) {
        const el = document.getElementById(loaderId);
        if (el) el.classList.toggle('hidden', !show);
    }

    function showChartError(containerId, message) {
        const el = document.getElementById(containerId);
        if (!el) return;
        el.innerHTML = `<div class="h-full min-h-[180px] flex items-center justify-center text-xs text-slate-400 px-4 text-center">${escapeHtml(message)}</div>`;
    }

    // Smooth quick-jump buttons inside Analytics
    document.querySelectorAll('[data-scroll-target]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const target = document.getElementById(btn.getAttribute('data-scroll-target'));
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
    });

    // "How to read" collapsible explainers on charts
    document.querySelectorAll('[data-explain-toggle]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const target = document.getElementById(btn.getAttribute('data-explain-toggle'));
            if (target) target.classList.toggle('hidden');
        });
    });

    // Map Lens Switcher (Homebuyer vs Investor)
    function updateMapLensText() {
        const el = document.getElementById('map-lens-summary');
        if (!el) return;
        const s = state.mapStats;
        if (state.mapLens === 'investor') {
            el.textContent = s
                ? `Investor Tip: Compare emerging pockets near ${s.lowName} (₹${s.lowRate.toLocaleString('en-IN')}/sqft) against established hubs like ${s.highName} (₹${s.highRate.toLocaleString('en-IN')}/sqft) — lower-rate sectors near expressways often carry stronger appreciation headroom.`
                : 'Investor Tip: Look for lower-rate pockets neighboring premium corridors for stronger medium-term capital appreciation.';
        } else {
            el.textContent = s
                ? `Homebuyer Tip: City-wide rates average around ₹${s.avgRate.toLocaleString('en-IN')}/sqft. For larger floor plans on a balanced budget, explore sectors priced below the city average.`
                : 'Homebuyer Tip: Zoom into your preferred commute zone — larger, cooler-colored bubbles generally give you more living space per Crore.';
        }
    }

    document.querySelectorAll('[data-lens]').forEach((btn) => {
        btn.addEventListener('click', () => {
            state.mapLens = btn.getAttribute('data-lens') || 'buyer';
            document.querySelectorAll('[data-lens]').forEach((b) => {
                const active = b === btn;
                b.classList.toggle('is-selected', active);
                b.classList.toggle('text-slate-400', !active);
            });
            updateMapLensText();
        });
    });

    // Amenity value driver pills
    document.querySelectorAll('[data-amenity-tip]').forEach((btn) => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('[data-amenity-tip]').forEach((b) => b.classList.remove('is-selected'));
            btn.classList.add('is-selected');
            const pill = document.getElementById('amenity-insight-pill');
            if (pill) pill.textContent = btn.getAttribute('data-amenity-tip');
        });
    });

    // Extract plain-English insights directly from live Plotly JSON
    function analyzeGeomapFigure(fig) {
        const trace = fig && Array.isArray(fig.data) ? fig.data[0] : null;
        if (!trace) return;
        const names = trace.hovertext || trace.text || [];
        const colors = (trace.marker && Array.isArray(trace.marker.color)) ? trace.marker.color : [];
        const pairs = [];
        for (let i = 0; i < Math.min(names.length, colors.length); i++) {
            const rate = Number(colors[i]);
            if (Number.isFinite(rate) && rate > 0) {
                pairs.push({ name: String(names[i]), rate: Math.round(rate) });
            }
        }
        if (pairs.length === 0) return;
        pairs.sort((a, b) => b.rate - a.rate);
        const high = pairs[0];
        const low = pairs[pairs.length - 1];
        const avg = Math.round(pairs.reduce((sum, p) => sum + p.rate, 0) / pairs.length);

        state.mapStats = { highName: high.name, highRate: high.rate, lowName: low.name, lowRate: low.rate, avgRate: avg };
        document.getElementById('map-insight-high').textContent = `${high.name} • ₹${high.rate.toLocaleString('en-IN')}/sqft`;
        document.getElementById('map-insight-low').textContent = `${low.name} • ₹${low.rate.toLocaleString('en-IN')}/sqft`;
        document.getElementById('map-insight-avg').textContent = `₹${avg.toLocaleString('en-IN')}/sqft across ${pairs.length} sectors`;
        updateMapLensText();
    }

    function analyzeScatterFigure(fig, propertyType) {
        const el = document.getElementById('scatter-insight-text');
        if (!el || !fig || !Array.isArray(fig.data)) return;
        let xs = [];
        let ys = [];
        fig.data.forEach((tr) => {
            if (Array.isArray(tr.x) && Array.isArray(tr.y)) {
                xs = xs.concat(tr.x.map(Number));
                ys = ys.concat(tr.y.map(Number));
            }
        });
        const valid = xs.map((x, i) => ({ x, y: ys[i] })).filter((p) => Number.isFinite(p.x) && p.x > 0 && Number.isFinite(p.y) && p.y > 0);
        if (valid.length === 0) return;
        const avgArea = Math.round(valid.reduce((s, p) => s + p.x, 0) / valid.length);
        const avgPrice = (valid.reduce((s, p) => s + p.y, 0) / valid.length).toFixed(2);
        const label = propertyType === 'house' ? 'Independent houses' : 'Apartments';
        el.textContent = `${label} average ${avgArea.toLocaleString('en-IN')} sq.ft at ~₹${avgPrice} Cr across ${valid.length.toLocaleString('en-IN')} tracked listings.`;
    }

    function analyzePieFigure(fig, sector) {
        const el = document.getElementById('pie-insight-text');
        if (!el || !fig || !Array.isArray(fig.data) || !fig.data[0]) return;
        const trace = fig.data[0];
        const labels = trace.labels || [];
        const values = trace.values || [];
        if (!labels.length) return;

        // Plotly Express px.pie without pre-aggregated values passes raw labels array
        const counts = {};
        if (values.length === labels.length) {
            labels.forEach((l, i) => { counts[l] = (counts[l] || 0) + Number(values[i] || 0); });
        } else {
            labels.forEach((l) => { counts[l] = (counts[l] || 0) + 1; });
        }
        const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
        const total = entries.reduce((s, [, v]) => s + v, 0);
        if (!entries.length || total <= 0) return;
        const [topLabel, topCount] = entries[0];
        const share = Math.round((topCount / total) * 100);
        const scope = sector === 'overall' ? 'across Gurgaon' : `in ${sector}`;
        el.textContent = `${topLabel} BHK homes lead ${scope} with ${share}% of available supply — offering the widest buyer choice and resale liquidity.`;
    }

    function analyzeBoxplotFigure(fig) {
        const strip = document.getElementById('boxplot-medians-strip');
        if (!strip || !fig || !Array.isArray(fig.data)) return;
        const buckets = {};
        fig.data.forEach((tr) => {
            const xs = Array.isArray(tr.x) ? tr.x : [];
            const ys = Array.isArray(tr.y) ? tr.y : [];
            for (let i = 0; i < Math.min(xs.length, ys.length); i++) {
                const k = String(xs[i]);
                const val = Number(ys[i]);
                if (Number.isFinite(val)) {
                    if (!buckets[k]) buckets[k] = [];
                    buckets[k].push(val);
                }
            }
        });
        const keys = Object.keys(buckets).sort((a, b) => Number(a) - Number(b));
        if (!keys.length) return;
        strip.innerHTML = '';
        keys.forEach((k) => {
            const arr = buckets[k].sort((a, b) => a - b);
            const med = arr[Math.floor(arr.length / 2)];
            const pill = document.createElement('span');
            pill.className = 'px-2.5 py-1 rounded-lg bg-slate-800/90 border border-slate-700 text-[11px] font-semibold text-slate-200';
            pill.textContent = `${k} BHK: ₹${med.toFixed(2)} Cr`;
            strip.appendChild(pill);
        });
    }

    async function renderPlotlyFromEndpoint(url, containerId, loaderId, extraLayout = {}, onParsed = null) {
        toggleLoader(loaderId, true);
        try {
            const response = await fetch(url);
            const fig = await response.json();
            if (!response.ok || fig.status === 'error') {
                throw new Error(fig.message || 'Unable to load chart right now.');
            }
            const mergedLayout = {
                ...fig.layout,
                autosize: true,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(15,23,42,0.35)',
                font: { family: 'Inter, system-ui, sans-serif', color: '#cbd5e1', size: 12 },
                ...extraLayout
            };
            await Plotly.newPlot(containerId, fig.data, mergedLayout, PLOTLY_CONFIG);
            if (typeof onParsed === 'function') onParsed(fig);
        } catch (err) {
            console.error(`Chart load error (${containerId}):`, err);
            showChartError(containerId, 'Chart is temporarily unavailable.');
        } finally {
            toggleLoader(loaderId, false);
        }
    }

    async function loadGeomap() {
        return renderPlotlyFromEndpoint(
            '/api/analytics/geomap',
            'plot-geomap',
            'geomap-loader',
            { margin: { l: 0, r: 0, t: 0, b: 0 }, plot_bgcolor: 'rgba(0,0,0,0)' },
            analyzeGeomapFigure
        );
    }

    async function loadScatterPlot() {
        const propertyType = document.getElementById('plot-scatter-select').value || 'flat';
        return renderPlotlyFromEndpoint(
            `/api/analytics/scatter?property_type=${encodeURIComponent(propertyType)}`,
            'plot-scatter',
            'scatter-loader',
            { margin: { l: 50, r: 16, t: 28, b: 44 }, title: '' },
            (fig) => analyzeScatterFigure(fig, propertyType)
        );
    }
    window.loadScatterPlot = loadScatterPlot;

    async function loadPieChart() {
        const sector = document.getElementById('plot-pie-select').value || 'overall';
        return renderPlotlyFromEndpoint(
            `/api/analytics/pie?sector=${encodeURIComponent(sector)}`,
            'plot-pie',
            'pie-loader',
            { margin: { l: 12, r: 12, t: 20, b: 12 }, title: '' },
            (fig) => analyzePieFigure(fig, sector)
        );
    }
    window.loadPieChart = loadPieChart;

    async function loadBoxPlot() {
        return renderPlotlyFromEndpoint(
            '/api/analytics/boxplot',
            'plot-boxplot',
            'boxplot-loader',
            { margin: { l: 50, r: 16, t: 20, b: 44 }, title: '' },
            analyzeBoxplotFigure
        );
    }

    async function loadBase64Image(url, imgId, loaderId) {
        const img = document.getElementById(imgId);
        toggleLoader(loaderId, true);
        if (img) img.classList.add('hidden');
        try {
            const response = await fetch(url);
            const data = await response.json();
            if (!response.ok || data.status === 'error' || !data.image) {
                throw new Error('Visual temporarily unavailable.');
            }
            if (img) {
                img.src = `data:image/png;base64,${data.image}`;
                img.classList.remove('hidden');
            }
        } catch (err) {
            console.error(`Visual error (${imgId}):`, err);
            const loader = document.getElementById(loaderId);
            if (loader) {
                loader.innerHTML = '<span class="text-xs text-slate-400">Visual is temporarily unavailable.</span>';
                loader.classList.remove('hidden');
                return;
            }
        }
        toggleLoader(loaderId, false);
    }

    async function loadAllAnalytics() {
        state.analyticsLoaded = true;
        await Promise.all([
            loadGeomap(),
            loadScatterPlot(),
            loadPieChart(),
            loadBoxPlot(),
            loadBase64Image('/api/analytics/distplot', 'plot-distplot', 'distplot-loader'),
            loadBase64Image('/api/analytics/wordcloud', 'plot-wordcloud', 'wordcloud-loader')
        ]);
        setTimeout(resizePlotlyCharts, 140);
    }

    // Segmented Flats/Houses toggle for Scatter Plot
    document.querySelectorAll('[data-scatter-toggle]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const val = btn.getAttribute('data-scatter-toggle');
            document.getElementById('plot-scatter-select').value = val;
            document.querySelectorAll('[data-scatter-toggle]').forEach((b) => {
                const active = b === btn;
                b.classList.toggle('is-selected', active);
                b.classList.toggle('text-slate-400', !active);
            });
            loadScatterPlot();
        });
    });

    const pieSelect = document.getElementById('plot-pie-select');
    if (pieSelect) pieSelect.addEventListener('change', loadPieChart);

    const refreshAnalyticsBtn = document.getElementById('refresh-analytics-btn');
    if (refreshAnalyticsBtn) {
        refreshAnalyticsBtn.addEventListener('click', () => {
            loadAllAnalytics();
            showToast('Refreshing market insights...', 'cyan');
        });
    }

    // =========================================================================
    // 8. HOME FINDER (RADIUS SEARCH + SIMILAR SOCIETIES)
    // =========================================================================
    const radiusSlider = document.getElementById('r_radius_slider');
    const radiusInput = document.getElementById('r_radius');
    const radiusBadge = document.getElementById('radius-live-badge');

    function updateRadiusBadge(val) {
        const num = parseFloat(val);
        if (radiusBadge && Number.isFinite(num)) radiusBadge.textContent = `${num.toFixed(1)} km`;
    }

    if (radiusSlider && radiusInput) {
        radiusSlider.addEventListener('input', () => {
            radiusInput.value = radiusSlider.value;
            updateRadiusBadge(radiusSlider.value);
        });
        radiusInput.addEventListener('input', () => {
            const val = parseFloat(radiusInput.value);
            if (Number.isFinite(val) && val <= 20) radiusSlider.value = val;
            updateRadiusBadge(val);
        });
    }

    document.querySelectorAll('[data-radius-preset]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const v = btn.getAttribute('data-radius-preset');
            if (radiusInput) radiusInput.value = v;
            if (radiusSlider) radiusSlider.value = v;
            updateRadiusBadge(v);
        });
    });

    function renderRadiusCards() {
        const resultsDiv = document.getElementById('radius-results');
        const toolbar = document.getElementById('radius-toolbar');
        const countEl = document.getElementById('radius-summary-count');
        const filterVal = (document.getElementById('radius-filter-input').value || '').trim().toLowerCase();
        const maxRadius = parseFloat(document.getElementById('r_radius').value) || 5;

        let list = state.radiusItems.filter((item) => item.name.toLowerCase().includes(filterVal));
        if (state.radiusSortAsc) {
            list.sort((a, b) => Number(a.distance) - Number(b.distance));
        } else {
            list.sort((a, b) => a.name.localeCompare(b.name));
        }

        resultsDiv.classList.remove('hidden');
        toolbar.classList.toggle('hidden', state.radiusItems.length === 0);
        if (countEl) countEl.textContent = `Showing ${list.length} of ${state.radiusItems.length} nearby properties`;
        resultsDiv.innerHTML = '';

        if (list.length === 0) {
            resultsDiv.innerHTML = `
                <div class="col-span-full rounded-xl bg-slate-900/70 border border-slate-800 p-5 text-center text-sm text-slate-400">
                    No matching properties found. Try expanding the distance radius.
                </div>`;
            return;
        }

        list.forEach((item, idx) => {
            const distNum = Number(item.distance) || 0;
            const closenessPct = Math.max(12, Math.min(100, Math.round((1 - distNum / Math.max(maxRadius, 1)) * 100)));
            const exactApt = state.apartmentsList.find((a) => a.toLowerCase() === String(item.name).toLowerCase());

            const card = document.createElement('div');
            card.className = 'stagger-item rounded-xl bg-slate-900/80 border border-slate-700/80 hover:border-cyan-400/50 p-4 flex flex-col justify-between gap-3 transition-all';
            card.style.animationDelay = `${Math.min(idx * 40, 400)}ms`;
            card.innerHTML = `
                <div class="space-y-2.5">
                    <div class="flex items-start justify-between gap-2">
                        <h4 class="text-sm font-bold text-white leading-snug">${escapeHtml(item.name)}</h4>
                        <span class="px-2 py-0.5 rounded-full text-[11px] font-bold bg-cyan-500/15 text-cyan-300 border border-cyan-400/25 shrink-0">${escapeHtml(item.distance)} km</span>
                    </div>
                    <div class="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <div class="h-full rounded-full bg-gradient-to-r from-cyan-400 to-indigo-500" style="width: ${closenessPct}%"></div>
                    </div>
                </div>
                ${exactApt ? `<button type="button" data-find-similar="${escapeHtml(exactApt)}" class="w-full py-1.5 rounded-lg bg-slate-800 hover:bg-indigo-600 text-xs font-semibold text-slate-200 hover:text-white transition-colors">Find Similar Societies →</button>` : ''}
            `;
            resultsDiv.appendChild(card);
        });

        resultsDiv.querySelectorAll('[data-find-similar]').forEach((btn) => {
            btn.addEventListener('click', () => {
                const propName = btn.getAttribute('data-find-similar');
                const aptSelect = document.getElementById('r_apartment');
                const aptFilter = document.getElementById('apt-search-filter');
                if (aptFilter) {
                    aptFilter.value = '';
                    populateSelect('r_apartment', state.apartmentsList);
                }
                if (aptSelect) {
                    aptSelect.value = propName;
                    recommendForm.dispatchEvent(new Event('submit', { cancelable: true }));
                    aptSelect.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
            });
        });
    }

    const radiusFilterInput = document.getElementById('radius-filter-input');
    if (radiusFilterInput) radiusFilterInput.addEventListener('input', renderRadiusCards);

    const radiusSortBtn = document.getElementById('radius-sort-btn');
    if (radiusSortBtn) {
        radiusSortBtn.addEventListener('click', () => {
            state.radiusSortAsc = !state.radiusSortAsc;
            radiusSortBtn.textContent = state.radiusSortAsc ? 'Sort: Nearest' : 'Sort: A–Z';
            renderRadiusCards();
        });
    }

    const radiusForm = document.getElementById('radius-form');
    if (radiusForm) {
        radiusForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const submitBtn = document.getElementById('radius-submit-btn');
            const location = document.getElementById('r_location').value;
            const radius = parseFloat(document.getElementById('r_radius').value);

            submitBtn.disabled = true;
            try {
                const response = await fetch('/api/recommend/search', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ location, radius })
                });
                const data = await response.json();
                if (!response.ok || data.status === 'error') {
                    throw new Error(data.message || 'Location search failed.');
                }
                state.radiusItems = Array.isArray(data.results) ? data.results : [];
                renderRadiusCards();
                showToast(`Found ${state.radiusItems.length} nearby propert${state.radiusItems.length === 1 ? 'y' : 'ies'}.`, 'cyan');
            } catch (err) {
                console.error('Radius search error:', err);
                showToast(err.message || 'Could not search nearby properties.', 'rose');
            } finally {
                submitBtn.disabled = false;
            }
        });
    }

    // Quick-filter search box for Similar Societies dropdown
    const aptSearchFilter = document.getElementById('apt-search-filter');
    if (aptSearchFilter) {
        aptSearchFilter.addEventListener('input', () => {
            const q = aptSearchFilter.value.trim().toLowerCase();
            const filtered = q
                ? state.apartmentsList.filter((name) => name.toLowerCase().includes(q))
                : state.apartmentsList;
            populateSelect('r_apartment', filtered.length ? filtered : ['No matching society']);
        });
    }

    const recommendForm = document.getElementById('recommend-form');
    if (recommendForm) {
        recommendForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const submitBtn = document.getElementById('recommend-submit-btn');
            const tableContainer = document.getElementById('recommend-table-container');
            const tbody = document.getElementById('recommend-tbody');
            const apartment = document.getElementById('r_apartment').value;

            if (!apartment || apartment === 'No matching society') return;

            submitBtn.disabled = true;
            try {
                const response = await fetch('/api/recommend/apartments', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ apartment })
                });
                const data = await response.json();
                if (!response.ok || data.status === 'error') {
                    throw new Error(data.message || 'Unable to find similar societies.');
                }

                const items = Array.isArray(data.results) ? data.results : [];
                tableContainer.classList.remove('hidden');
                tbody.innerHTML = '';

                if (items.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="4" class="px-5 py-6 text-center text-sm text-slate-400">No similar societies found.</td></tr>';
                    return;
                }

                items.forEach((item, idx) => {
                    const rawScore = Number(item.score);
                    const pct = Number.isFinite(rawScore)
                        ? Math.min(100, Math.max(0, Math.round(rawScore <= 1 ? rawScore * 100 : rawScore)))
                        : 0;
                    const badgeLabel = pct >= 85 ? 'Top Match' : pct >= 70 ? 'Strong Match' : 'Good Alternative';

                    const tr = document.createElement('tr');
                    tr.className = 'stagger-item hover:bg-slate-800/60 transition-colors';
                    tr.style.animationDelay = `${idx * 60}ms`;
                    tr.innerHTML = `
                        <td class="px-5 py-4 text-xs font-bold text-slate-500">#${idx + 1}</td>
                        <td class="px-5 py-4">
                            <p class="text-sm font-bold text-white">${escapeHtml(item.property)}</p>
                            <span class="inline-block mt-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-400/25">${badgeLabel}</span>
                        </td>
                        <td class="px-5 py-4 min-w-[190px]">
                            <div class="flex items-center gap-3">
                                <div class="flex-1 h-2 rounded-full bg-slate-800 overflow-hidden">
                                    <div class="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400" style="width: ${pct}%"></div>
                                </div>
                                <span class="text-xs font-bold text-emerald-300 w-10 text-right">${pct}%</span>
                            </div>
                        </td>
                        <td class="px-5 py-4 text-right whitespace-nowrap">
                            <button type="button" data-copy-society="${escapeHtml(item.property)}" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-indigo-600 text-xs font-semibold text-slate-200 hover:text-white transition-colors">Copy Name</button>
                        </td>
                    `;
                    tbody.appendChild(tr);
                });

                tbody.querySelectorAll('[data-copy-society]').forEach((btn) => {
                    btn.addEventListener('click', () => {
                        const name = btn.getAttribute('data-copy-society');
                        copyText(name).then(() => showToast(`Copied "${name}"`, 'cyan'));
                    });
                });

                showToast(`Found ${items.length} similar societies.`, 'emerald');
            } catch (err) {
                console.error('Recommender error:', err);
                showToast(err.message || 'Could not load recommendations.', 'rose');
            } finally {
                submitBtn.disabled = false;
            }
        });
    }

    // =========================================================================
    // 9. INITIALIZE
    // =========================================================================
    loadOptions();
})();