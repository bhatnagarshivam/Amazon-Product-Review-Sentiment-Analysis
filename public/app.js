let sessionData = { positive: 0, neutral: 0, negative: 0 };
let sentimentChart = null;

function switchTab(tabName) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(el => el.classList.remove('active'));
    
    if(tabName === 'single') {
        document.getElementById('single-tab').classList.add('active');
        event.currentTarget.classList.add('active');
    } else {
        document.getElementById('analytics-tab').classList.add('active');
        event.currentTarget.classList.add('active');
        renderChart();
    }
}

async function analyzeSingleText() {
    const textInput = document.getElementById('review-input').value;
    if (!textInput.trim()) return alert("Review payload text area is currently empty.");

    try {
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: textInput })
        });
        const data = await response.json();

        if (data.status === "success") {
            sessionData[data.sentiment]++;
            updateCounters();
            
            const badge = document.getElementById('sentiment-badge');
            badge.className = `badge ${data.sentiment}`;
            badge.innerText = data.sentiment.toUpperCase();
            document.getElementById('result-container').classList.remove('hidden');
        }
    } catch (e) {
        alert("Flask API unreachable. Ensure server.py is running.");
    }
}

async function submitFeedback(correctedSentiment) {
    const textInput = document.getElementById('review-input').value;
    
    try {
        const response = await fetch('http://127.0.0.1:5000/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: textInput, corrected_sentiment: correctedSentiment })
        });
        const data = await response.json();
        if(data.status === "success") {
            alert("🎯 Online Learning Update Confirmed! Weights adapted instantly.");
            document.getElementById('result-container').classList.add('hidden');
            document.getElementById('review-input').value = "";
        }
    } catch(e) {
        alert("Failed to post online streaming correction vector.");
    }
}

function updateCounters() {
    const total = sessionData.positive + sessionData.neutral + sessionData.negative;
    document.getElementById('total-count').innerText = total;
    document.getElementById('pos-count').innerText = sessionData.positive;
    document.getElementById('neu-count').innerText = sessionData.neutral;
    document.getElementById('neg-count').innerText = sessionData.negative;
}

function renderChart() {
    const ctx = document.getElementById('sentimentChart').getContext('2d');
    if (sentimentChart) sentimentChart.destroy();
    
    sentimentChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Positive', 'Neutral', 'Negative'],
            datasets: [{
                data: [sessionData.positive, sessionData.neutral, sessionData.negative],
                backgroundColor: ['#10b981', '#eab308', '#ef4444']
            }]
        },
        options: {
            responsive: true,
            plugins: { legend: { display: false } },
            scales: { y: { grid: { color: '#334155' } } }
        }
    });
}