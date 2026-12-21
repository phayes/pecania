// mdBook loads additional scripts after its built-in highlight.js pass.
hljs.registerLanguage("wesl", (hljs) => ({
    keywords: {
        keyword: "alias const fn import let override public return struct var if else for loop break continue",
        type: "array atomic bool f16 f32 i32 u32 vec2 vec3 vec4 vec2f vec3f vec4f vec2i vec3i vec4i vec2u vec3u vec4u ptr",
        literal: "true false",
    },
    contains: [
        hljs.C_LINE_COMMENT_MODE,
        { className: "meta", begin: /@\w+/ },
        { className: "number", begin: /\b(?:0x[\da-fA-F]+|\d+(?:\.\d*)?)[uif]?\b/ },
        { className: "title function_", begin: /\b\w+(?=\()/ },
    ],
}));
document.querySelectorAll("pre code.language-wesl").forEach((code) => hljs.highlightBlock(code));

// Wrap long paths and names at separators without changing the copied text.
for (const code of document.querySelectorAll("main h1 code, main h3 code, #mdbook-sidebar code")) {
    const separator = code.textContent.includes("::") ? "::" : "_";
    const parts = code.textContent.split(separator);
    code.textContent = parts.shift();
    for (const part of parts) code.append(separator, document.createElement("wbr"), part);
}
