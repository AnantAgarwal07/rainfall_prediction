/**
 * RainCast AI — Frontend Application Logic
 * Handles prediction form, gauge animation, risk display, and model info loading.
 */

// ── Rain Effect ─────────────────────────────────────────────────────────────

class RainEffect {
    constructor(canvas) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.drops = [];
        this.maxDrops = 100;
        this.resize();
        window.addEventListener('resize', () => this.resize());
        this.init();
        this.animate();
    }

    resize() {
        this.canvas.width = window.innerWidth;
        this.canvas.height = window.innerHeight;
    }

    init() {
        for (let i = 0; i < this.maxDrops; i++) {
            this.drops.push(this.createDrop());
        }
    }

    createDrop() {
        return {
            x: Math.random() * this.canvas.width,
            y: Math.random() * this.canvas.height,
            length: Math.random() * 20 + 10,
            speed: Math.random() * 3 + 2,
            opacity: Math.random() * 0.3 + 0.1,
            thickness: Math.random() * 1.5 + 0.5,
        };
    }

    animate() {
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

        this.drops.forEach(drop => {
            this.ctx.beginPath();
            this.ctx.moveTo(drop.x, drop.y);
            this.ctx.lineTo(drop.x + 0.5, drop.y + drop.length);
            this.ctx.strokeStyle = `rgba(100, 150, 255, ${drop.opacity})`;
            this.ctx.lineWidth = drop.thickness;
            this.ctx.stroke();

            drop.y += drop.speed;

            if (drop.y > this.canvas.height) {
                drop.y = -drop.length;
                drop.x = Math.random() * this.canvas.width;
            }
        });

        requestAnimationFrame(() => this.animate());
    }
}

// Initialize rain
const rainCanvas = document.getElementById('rainCanvas');
if (rainCanvas) {
    new RainEffect(rainCanvas);
}

// ── Slider Sync ─────────────────────────────────────────────────────────────

const params = ['u10', 'v10', 'hcc', 'lcc', 'lsrr_mean'];

params.forEach(param => {
    const slider = document.getElementById(`${param}_slider`);
    const input = document.getElementById(param);

    if (slider && input) {
        slider.addEventListener('input', () => {
            input.value = parseFloat(slider.value).toFixed(
                param === 'lsrr_mean' ? 5 : 2
            );
        });

        input.addEventListener('input', () => {
            const val = parseFloat(input.value);
            if (!isNaN(val)) {
                slider.value = val;
            }
        });
    }
});

// ── Prediction Form ─────────────────────────────────────────────────────────

const form = document.getElementById('predictionForm');
const predictBtn = document.getElementById('predictBtn');
const resultPlaceholder = document.getElementById('resultPlaceholder');
const resultContent = document.getElementById('resultContent');
const precautionCard = document.getElementById('precautionCard');

form.addEventListener('submit', async (e) => {
    e.preventDefault();

    // Gather input values
    const data = {};
    params.forEach(param => {
        data[param] = parseFloat(document.getElementById(param).value);
    });

    // Validate
    for (const [key, val] of Object.entries(data)) {
        if (isNaN(val)) {
            alert(`Please enter a valid number for ${key}`);
            return;
        }
    }

    // Show loading state
    predictBtn.classList.add('loading');
    predictBtn.disabled = true;

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });

        const result = await response.json();

        if (result.error) {
            alert(`Error: ${result.error}`);
            return;
        }

        displayResult(result);
    } catch (err) {
        console.error('Prediction error:', err);
        alert('Failed to get prediction. Is the server running?');
    } finally {
        predictBtn.classList.remove('loading');
        predictBtn.disabled = false;
    }
});

// ── Display Result ──────────────────────────────────────────────────────────

function displayResult(result) {
    const { precipitation_mm, risk } = result;

    // Show result content, hide placeholder
    resultPlaceholder.classList.add('hidden');
    resultContent.classList.remove('hidden');

    // Animate gauge
    animateGauge(precipitation_mm, risk.color);

    // Update risk badge
    const riskBadge = document.getElementById('riskBadge');
    const riskIcon = document.getElementById('riskIcon');
    const riskCategory = document.getElementById('riskCategory');
    const riskDescription = document.getElementById('riskDescription');

    riskIcon.textContent = risk.icon;
    riskCategory.textContent = risk.category;
    riskBadge.style.background = hexToRgba(risk.color, 0.15);
    riskBadge.style.borderColor = hexToRgba(risk.color, 0.4);
    riskBadge.style.color = risk.color;

    // Severity descriptions
    const descriptions = {
        safe: 'Conditions are normal. No weather-related hazards expected.',
        low: 'Moderate rainfall expected. Take basic precautions.',
        moderate: 'Significant rainfall predicted. Be prepared for disruptions.',
        high: 'Very heavy rainfall expected. High risk of flooding.',
        extreme: 'EXTREME rainfall predicted. Dangerous conditions imminent.',
    };
    riskDescription.textContent = descriptions[risk.severity] || '';

    // Show precautions
    displayPrecautions(risk.precautions, risk.color, risk.severity);
}

// ── Gauge Animation ─────────────────────────────────────────────────────────

function animateGauge(value, color) {
    const gaugeFill = document.getElementById('gaugeFill');
    const gaugeValue = document.getElementById('gaugeValue');

    // Max gauge value (120mm for full ring)
    const maxVal = 120;
    const clampedVal = Math.min(value, maxVal);
    const circumference = 2 * Math.PI * 85; // r = 85
    const offset = circumference * (1 - clampedVal / maxVal);

    gaugeFill.style.strokeDasharray = circumference;
    gaugeFill.style.strokeDashoffset = offset;
    gaugeFill.style.stroke = color;

    // Animate number counter
    animateCounter(gaugeValue, value, 1500);
}

function animateCounter(element, target, duration) {
    const start = performance.now();
    const startVal = parseFloat(element.textContent) || 0;

    function update(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
        const current = startVal + (target - startVal) * eased;
        element.textContent = current.toFixed(2);

        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}

// ── Precautions Display ─────────────────────────────────────────────────────

function displayPrecautions(precautions, color, severity) {
    const list = document.getElementById('precautionList');
    list.innerHTML = '';

    const icons = {
        safe: '✅',
        low: '🌂',
        moderate: '⚠️',
        high: '🚨',
        extreme: '🆘',
    };

    precautions.forEach((text, index) => {
        const li = document.createElement('li');
        li.className = 'precaution-item';
        li.style.animationDelay = `${index * 0.1}s`;
        li.style.borderLeftColor = color;
        li.innerHTML = `
            <span class="precaution-icon">${icons[severity] || '⚠️'}</span>
            <span>${text}</span>
        `;
        list.appendChild(li);
    });

    precautionCard.classList.remove('hidden');
}

// ── Load Model Info ─────────────────────────────────────────────────────────

async function loadModelInfo() {
    try {
        const response = await fetch('/model-info');
        const meta = await response.json();

        if (meta.error) return;

        const best = meta.best_model;
        const results = meta.results[best];

        // Update hero stats
        const totalSamples = meta.train_samples + meta.test_samples;
        document.getElementById('stat-samples').textContent =
            totalSamples > 1000000
                ? `${(totalSamples / 1000000).toFixed(1)}M`
                : `${(totalSamples / 1000).toFixed(0)}K`;
        document.getElementById('stat-r2').textContent = results.r2.toFixed(3);

        // Update metrics section
        document.getElementById('metric-rmse').textContent = results.rmse.toFixed(4);
        document.getElementById('metric-mae').textContent = results.mae.toFixed(4);
        document.getElementById('metric-r2').textContent = results.r2.toFixed(4);
        document.getElementById('metric-model').textContent =
            best === 'xgboost' ? 'XGBoost' : 'Random Forest';

        // Feature importance bars
        if (results.importance) {
            renderImportanceBars(results.importance);
        }
    } catch (err) {
        console.error('Failed to load model info:', err);
    }
}

function renderImportanceBars(importance) {
    const container = document.getElementById('importanceBars');
    container.innerHTML = '';

    const featureLabels = {
        u10: 'U-Wind (u10)',
        v10: 'V-Wind (v10)',
        hcc: 'High Cloud',
        lcc: 'Low Cloud',
        lsrr_mean: 'Rain Rate',
    };

    const maxVal = Math.max(...Object.values(importance));

    // Sort by importance descending
    const sorted = Object.entries(importance).sort((a, b) => b[1] - a[1]);

    sorted.forEach(([feature, value], index) => {
        const percentage = (value / maxVal) * 100;
        const row = document.createElement('div');
        row.className = 'importance-row';
        row.innerHTML = `
            <span class="importance-label">${featureLabels[feature] || feature}</span>
            <div class="importance-bar-wrapper">
                <div class="importance-bar" style="width: 0%; transition-delay: ${index * 0.15}s"></div>
            </div>
            <span class="importance-value">${(value * 100).toFixed(1)}%</span>
        `;
        container.appendChild(row);

        // Trigger animation after DOM insert
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                row.querySelector('.importance-bar').style.width = `${percentage}%`;
            });
        });
    });
}

// ── Smooth Scroll for Nav Links ─────────────────────────────────────────────

document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', (e) => {
        const href = link.getAttribute('href');
        if (href && href.startsWith('#')) {
            e.preventDefault();
            const target = document.querySelector(href);
            if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }

            // Update active state
            document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
            link.classList.add('active');
        }
    });
});

// ── Scroll Spy for Nav ──────────────────────────────────────────────────────

const sections = document.querySelectorAll('.section, .hero');
const navLinks = document.querySelectorAll('.nav-link');

const observerOptions = {
    root: null,
    rootMargin: '-20% 0px -80% 0px',
    threshold: 0,
};

const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            const id = entry.target.id;
            navLinks.forEach(link => {
                link.classList.toggle(
                    'active',
                    link.getAttribute('href') === `#${id}`
                );
            });
        }
    });
}, observerOptions);

sections.forEach(section => {
    if (section.id) observer.observe(section);
});

// ── Utility ─────────────────────────────────────────────────────────────────

function hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// ── Init ────────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    loadModelInfo();
});
