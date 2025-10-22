const API_BASE = 'http://localhost:5000';

// Helper function to safely set text content
function setTextContent(id, text) {
    const element = document.getElementById(id);
    if (element) {
        element.textContent = text;
        element.style.display = text ? 'block' : 'none';
    }
}

// Helper function to set status with appropriate styling
function setStatus(id, message, type = 'info') {
    const element = document.getElementById(id);
    if (element) {
        element.textContent = message;
        element.className = `status-message status-${type}`;
        element.style.display = message ? 'block' : 'none';
    }
}

// Helper function to show loading state
function setLoading(buttonId, loading = true) {
    const button = document.getElementById(buttonId);
    if (button) {
        button.disabled = loading;
        button.innerHTML = loading ?
            '<i class="fas fa-spinner fa-spin"></i> Processing...' :
            button.innerHTML.replace('<i class="fas fa-spinner fa-spin"></i> Processing...', button.textContent);
    }
}

document.addEventListener('DOMContentLoaded', async () => {
    await loadMeetingList();
    await loadPaperList();
});

async function loadMeetingList() {
    try {
        const response = await fetch(`${API_BASE}/list_meetings`);
        const data = await response.json();
        const select = document.getElementById('meetingSelect');
        select.innerHTML = '<option value="">Select a meeting transcript...</option>';
        data.meetings.forEach(file => {
            const option = document.createElement('option');
            option.value = file;
            option.textContent = file;
            select.appendChild(option);
        });
    } catch (error) {
        console.error('Failed to load meetings:', error);
        const select = document.getElementById('meetingSelect');
        if (select) {
            select.innerHTML = `<option value="">❌ Error loading meetings</option>`;
        }
    }
}

async function loadPaperList() {
    try {
        const response = await fetch(`${API_BASE}/list_papers`);
        const data = await response.json();
        const select = document.getElementById('paperSelect');
        select.innerHTML = '<option value="">Select a research paper...</option>';
        data.papers.forEach(file => {
            const option = document.createElement('option');
            option.value = file;
            option.textContent = file;
            select.appendChild(option);
        });
    } catch (error) {
        console.error('Failed to load papers:', error);
        const select = document.getElementById('paperSelect');
        if (select) {
            select.innerHTML = `<option value="">❌ Error loading papers</option>`;
        }
    }
}

document.getElementById('processBtn').addEventListener('click', async () => {
    const selectedFile = document.getElementById('meetingSelect').value;
    if (!selectedFile) {
        setStatus('processingStatus', '⚠️ Please select a meeting transcript first', 'warning');
        return;
    }

    setLoading('processBtn', true);
    setStatus('processingStatus', '🔄 Processing meeting transcript...', 'processing');

    try {
        const response = await fetch(`${API_BASE}/process_meeting`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ source: 'file', input: `data/${selectedFile}` }),
        });

        const data = await response.json();

        if (response.ok) {
            setTextContent('summary', data.summary);
            setTextContent('actions', data.actions);
            setStatus('processingStatus', '✅ Meeting processed successfully!', 'success');

            // Enable Q&A section
            const questionInput = document.getElementById('questionInput');
            const sourceSelect = document.getElementById('sourceSelect');
            const askBtn = document.getElementById('askBtn');
            if (questionInput) questionInput.disabled = false;
            if (sourceSelect) sourceSelect.disabled = false;
            if (askBtn) askBtn.disabled = false;
        } else {
            setStatus('processingStatus', `❌ Error: ${data.error}`, 'error');
        }
    } catch (error) {
        setStatus('processingStatus', `❌ Error: ${error.message}`, 'error');
    } finally {
        setLoading('processBtn', false);
    }
});

document.getElementById('processPaperBtn').addEventListener('click', async () => {
    const selectedFile = document.getElementById('paperSelect').value;
    if (!selectedFile) {
        setStatus('paperStatus', '⚠️ Please select a research paper first', 'warning');
        return;
    }

    setLoading('processPaperBtn', true);
    setStatus('paperStatus', '🔄 Processing research paper...', 'processing');

    // For now, just show a message. Paper processing would need additional backend work
    setTimeout(() => {
        setStatus('paperStatus', `📄 Selected: ${selectedFile}. Paper processing integration coming soon!`, 'success');
        setLoading('processPaperBtn', false);
    }, 2000);
});

document.getElementById('askBtn').addEventListener('click', async () => {
    const question = document.getElementById('questionInput').value.trim();
    const source = document.getElementById('sourceSelect').value;

    if (!question) {
        setTextContent('answer', '⚠️ Please enter a question');
        return;
    }

    setLoading('askBtn', true);
    setTextContent('answer', '🤔 Thinking...');

    try {
        const response = await fetch(`${API_BASE}/ask_question`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ question: question, source: source }),
        });

        const data = await response.json();

        if (response.ok) {
            setTextContent('answer', data.answer);
        } else {
            setTextContent('answer', `❌ Error: ${data.error}`);
        }
    } catch (error) {
        setTextContent('answer', `❌ Error: ${error.message}`);
    } finally {
        setLoading('askBtn', false);
    }
});