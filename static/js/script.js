
const menuToggle = document.getElementById("menuToggle");
const sidebar = document.getElementById("sidebar");

if (menuToggle && sidebar) {
    menuToggle.addEventListener("click", function () {
        sidebar.classList.toggle("show");
    });
}


// ==========================================
// STROKECARE CHATBOT JAVASCRIPT
// ==========================================

const chatbotToggle = document.getElementById("chatbotToggle");
const chatbotWindow = document.getElementById("chatbotWindow");
const chatbotClose = document.getElementById("chatbotClose");

const chatbotInput = document.getElementById("chatbotInput");
const chatbotSend = document.getElementById("chatbotSend");
const chatbotMessages = document.getElementById("chatbotMessages");

// Membuka chatbot
chatbotToggle.addEventListener("click", function () {
    chatbotWindow.classList.toggle("active");

    if (chatbotWindow.classList.contains("active")) {
        chatbotInput.focus();
    }
});

// Menutup chatbot
chatbotClose.addEventListener("click", function () {
    chatbotWindow.classList.remove("active");
});

// Menambahkan pesan ke tampilan
function addChatMessage(message, sender) {

    const messageWrapper = document.createElement("div");
    messageWrapper.classList.add("chat-message");

    if (sender === "user") {
        messageWrapper.classList.add("user-message");
    }

    if (sender === "bot") {
        const avatar = document.createElement("div");
        avatar.classList.add("message-avatar");
        avatar.innerHTML = '<i class="bi bi-robot"></i>';

        messageWrapper.appendChild(avatar);
    }

    const content = document.createElement("div");
    content.classList.add("message-content");

    // Menggunakan textContent agar pesan tidak dianggap sebagai HTML
    content.textContent = message;

    messageWrapper.appendChild(content);
    chatbotMessages.appendChild(messageWrapper);

    chatbotMessages.scrollTop = chatbotMessages.scrollHeight;

    return messageWrapper;
}

// Mengirim pesan
async function sendChatMessage(question = null) {

    const message = (question || chatbotInput.value).trim();

    if (!message || chatbotSend.disabled) {
        return;
    }

    addChatMessage(message, "user");

    chatbotInput.value = "";
    chatbotSend.disabled = true;

    const loadingMessage = addChatMessage(
        "Sedang menyiapkan jawaban...",
        "bot"
    );

    try {
        const response = await fetch("/chatbot", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: message
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.reply || "Terjadi kesalahan.");
        }

        loadingMessage.querySelector(".message-content").textContent =
            data.reply;

    } catch (error) {

        loadingMessage.querySelector(".message-content").textContent =
            "Maaf, terjadi kesalahan saat menghubungkan chatbot. Silakan coba lagi.";

        console.error("Chatbot error:", error);

    } finally {
        chatbotSend.disabled = false;
        chatbotInput.focus();
    }
}

// Klik tombol kirim
chatbotSend.addEventListener("click", function (event) {
    event.preventDefault();
    sendChatMessage();
});

// Kirim pesan menggunakan Enter
chatbotInput.addEventListener("keydown", function (event) {

    if (event.key === "Enter") {
        sendChatMessage();
    }

});



// ==========================================
// CHATBOT QUICK QUESTIONS
// ==========================================

chatbotMessages.addEventListener("click", function (event) {

    const button = event.target.closest(".quick-question-btn");

    if (!button) {
        return;
    }

    const question = button.dataset.question;

    if (question) {
        // Masukkan pertanyaan ke kolom input
        chatbotInput.value = question;

        // Fokuskan kursor ke kolom input
        chatbotInput.focus();
    }

});
