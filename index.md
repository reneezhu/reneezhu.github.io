---
title: Home
title_zh: 首页
---

<section class="hero">
  <h1><span lang="en">Hi, I'm Renee</span><span lang="zh">你好，我是 Renee</span> <span class="wave">👋</span></h1>
  <p class="hero-tagline">{% include t.html en="Where I dump my thoughts." zh="随手倒出脑子里的想法。" %}</p>
  <p class="hero-intro" lang="en">I'm a software engineer working on LLM serving efficiency: making large models faster and cheaper to run. I write here to learn for real. In the agent era it's never been easier to feel like you understand something without actually understanding it, and writing it down is how I check. Away from the keyboard I bake, and the recipes live here too.</p>
  <p class="hero-intro" lang="zh">我是一名软件工程师，做大模型推理服务（LLM serving）的效率优化，让大模型跑得更快、更省。写博客是为了真正地学：在 agent 时代，“以为自己懂了”变得前所未有地容易，也格外容易让人陷进去，而把想法写下来，是我检验自己是否真懂的方式。离开键盘的时候我喜欢烘焙，方子也都记在这里。</p>
</section>

<div class="section-head">
  <h2>{% include t.html en="Recent posts" zh="最近随笔" %}</h2>
  <a href="{{ '/posts/' | relative_url }}">{% include t.html en="All posts →" zh="全部随笔 →" %}</a>
</div>

<ul class="post-list">
{% for post in site.posts limit:5 %}
  <li><a href="{{ post.url | relative_url }}">{% include t.html en=post.title zh=post.title_zh %}</a><time>{{ post.date | date: "%b %-d, %Y" }}</time></li>
{% endfor %}
</ul>
