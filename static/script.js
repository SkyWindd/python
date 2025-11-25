document.getElementById("send").onclick = async function () {
  const text = document.getElementById("inp").value;
  const res = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  const data = await res.json();
  const chat = document.getElementById("chat");
  chat.scrollTop = chat.scrollHeight;
  chat.innerHTML += `<div><b>Bạn:</b> ${text}</div>`;
  chat.innerHTML += `<div><b>Bot:</b> ${data.reply}</div>`;
};
