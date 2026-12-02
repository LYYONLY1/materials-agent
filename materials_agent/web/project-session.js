const account = document.getElementById("project-session");

fetch("/api/session").then(async response => {
  if (!response.ok) return;
  const session = await response.json();
  if (session.role === "local") return;
  const name = document.createElement("span");
  name.textContent = session.project_id + " · " + session.member + (session.role === "viewer" ? "（只读）" : "");
  const signout = document.createElement("button");
  signout.type = "button";
  signout.textContent = "退出项目";
  signout.onclick = async () => {
    const response = await fetch("/api/session", {method: "DELETE"});
    if (response.ok) location.replace("/signin");
  };
  account.append(name, " ", signout);
  account.hidden = false;
}).catch(() => {});
