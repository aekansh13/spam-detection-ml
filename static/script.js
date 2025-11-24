// DOM Elements
const messageInput = document.getElementById('messageInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const charCount = document.getElementById('charCount');
const resultsSection = document.getElementById('resultsSection');
const predictionResult = document.getElementById('predictionResult');
const resultIcon = document.getElementById('resultIcon');
const confidenceValue = document.getElementById('confidenceValue');
const confidenceBar = document.getElementById('confidenceBar');
const spamProb = document.getElementById('spamProb');
const hamProb = document.getElementById('hamProb');
const spamBar = document.getElementById('spamBar');
const hamBar = document.getElementById('hamBar');
const messagePreview = document.getElementById('messagePreview');
const exampleButtons = document.querySelectorAll('.example-btn');

// Character count update
messageInput.addEventListener('input', updateCharCount);

function updateCharCount() {
    const count = messageInput.value.length;
    charCount.textContent = `${count} characters`;
    analyzeBtn.disabled = count === 0;
}

// Example buttons
exampleButtons.forEach(button => {
    button.addEventListener('click', () => {
        messageInput.value = button.getAttribute('data-message');
        updateCharCount();
    });
});

// Analyze button click
analyzeBtn.addEventListener('click', analyzeMessage);

async function analyzeMessage() {
    const message = messageInput.value.trim();

    if (!message) return;

    // Show loading state
    analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    analyzeBtn.disabled = true;

    try {
        const response = await fetch('/check_spam', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ message: message })
        });

        const data = await response.json();
        displayResults(data);

    } catch (error) {
        console.error('Error:', error);
        alert('Error analyzing message. Please try again.');
    } finally {
        // Reset button
        analyzeBtn.innerHTML = '<i class="fas fa-search"></i> Analyze for Spam';
        analyzeBtn.disabled = false;
    }
}

function displayResults(data) {
    // Show results section
    resultsSection.classList.remove('hidden');

    // Update prediction
    predictionResult.textContent = data.prediction === 'spam' ? '🚫 SPAM DETECTED' : '✅ LEGITIMATE EMAIL';
    predictionResult.className = `prediction-result ${data.prediction}`;

    // Update icon
    resultIcon.innerHTML = data.prediction === 'spam' ?
        '<i class="fas fa-exclamation-triangle" style="color: #dc2626;"></i>' :
        '<i class="fas fa-check-circle" style="color: #16a34a;"></i>';

    // Update confidence
    confidenceValue.textContent = `${data.confidence}%`;
    confidenceBar.style.width = `${data.confidence}%`;

    // Update probabilities with animation
    animateValue(spamProb, 0, data.spam_probability, 1000);
    animateValue(hamProb, 0, data.ham_probability, 1000);

    // Animate probability bars
    setTimeout(() => {
        spamBar.style.width = `${data.spam_probability}%`;
        hamBar.style.width = `${data.ham_probability}%`;
    }, 100);

    // Update message preview
    messagePreview.textContent = `"${data.message}"`;

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Utility function to animate number values
function animateValue(element, start, end, duration) {
    const range = end - start;
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);

        // Easing function
        const easeOutQuart = 1 - Math.pow(1 - progress, 4);
        const value = start + (range * easeOutQuart);

        element.textContent = `${Math.round(value)}%`;

        if (progress < 1) {
            requestAnimationFrame(update);
        } else {
            element.textContent = `${end}%`;
        }
    }

    requestAnimationFrame(update);
}

// Enter key to submit
messageInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        analyzeMessage();
    }
});

// Initialize
updateCharCount();