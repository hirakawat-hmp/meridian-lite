// ```math は KaTeX、```mermaid は Mermaid で表示する。GitHub でも同じ書き方で表示される。
(async () => {
  const cdn = "https://cdn.jsdelivr.net/npm/";
  const load = (src) => new Promise((ok, ng) => {
    const s = document.createElement("script");
    s.src = src; s.onload = ok; s.onerror = ng;
    document.head.append(s);
  });
  const swap = (lang, cls) => [...document.querySelectorAll(`code.language-${lang}`)].map((code) => {
    const div = document.createElement("div");
    div.className = cls;
    div.textContent = code.textContent;
    const pre = code.closest("pre");
    (pre.closest(".code-wrapper") ?? pre).replaceWith(div);
    return div;
  });

  if (document.querySelector("code.language-math")) {
    const css = document.createElement("link");
    css.rel = "stylesheet"; css.href = cdn + "katex@0.19.4/dist/katex.min.css";
    document.head.append(css);
    await load(cdn + "katex@0.19.4/dist/katex.min.js");
    for (const el of swap("math", "math-block"))
      katex.render(el.textContent, el, { displayMode: true, throwOnError: false });
  }
  if (document.querySelector("code.language-mermaid")) {
    await load(cdn + "mermaid@13.0.0/dist/mermaid.min.js");
    const dark = ["coal", "navy", "ayu"].some((t) => document.documentElement.classList.contains(t));
    mermaid.initialize({ startOnLoad: false, theme: dark ? "dark" : "default" });
    await mermaid.run({ nodes: swap("mermaid", "mermaid") });
  }
})();
