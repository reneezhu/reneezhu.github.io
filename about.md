---
title: About
title_zh: 关于
permalink: /about/
---

<div lang="en" markdown="1">

# About me

I'm Renee, a software engineer working on **LLM serving efficiency**: the systems work that makes large language models faster and cheaper to run in production.

## Why this blog

This blog was inspired by [Lilian Weng's Lil'Log](https://lilianweng.github.io/), whose long, careful posts show how much writing can clarify thinking.

Writing is how I make sure I've actually learned something. In the agent era, fake learning has become extremely easy: you can skim a generated summary, nod along, and walk away feeling like you understand, when you couldn't explain it from scratch. That feeling is a trap. Writing a post forces me to work through the details, find the gaps, and build an understanding I can stand behind.

So these posts are mostly notes to myself, written carefully enough that they might help someone else too.

## Recent posts

<ul class="post-list">
{% for post in site.posts limit:5 %}
  <li><a href="{{ post.url | relative_url }}">{% include t.html en=post.title zh=post.title_zh %}</a><time>{{ post.date | date: "%b %-d, %Y" }}</time></li>
{% endfor %}
</ul>

<aside class="sidenote">Side note: I'm also into baking, so you'll find a few of my recipes here too.</aside>

## Contact

- GitHub: [@reneezhu](https://github.com/reneezhu)
- Email: [reneezhu1994@gmail.com](mailto:reneezhu1994@gmail.com)

</div>
<div lang="zh" markdown="1">

# 关于我

我是 Renee，一名软件工程师，做**大模型推理服务（LLM serving）的效率优化**：让大语言模型在生产环境里跑得更快、更省。

## 为什么写博客

开这个博客，是受了 [Lilian Weng 的 Lil'Log](https://lilianweng.github.io/) 的启发。她那些细致的长文让我看到，写作能把思考梳理得多清楚。

写下来，是我确认自己真的学会了的方式。在 agent 时代，“假学习”变得非常容易：读一段生成的总结，频频点头，就觉得自己懂了，可真要从头讲一遍却讲不出来。这种感觉很容易让人陷进去。写一篇文章，逼着我把细节想清楚、找到自己没懂的地方，最后得到一个真正站得住的理解。

所以这里的文章，主要是写给自己的笔记，只是写得足够认真，希望也能帮到别人。

## 最近随笔

<ul class="post-list">
{% for post in site.posts limit:5 %}
  <li><a href="{{ post.url | relative_url }}">{% include t.html en=post.title zh=post.title_zh %}</a><time>{{ post.date | date: "%b %-d, %Y" }}</time></li>
{% endfor %}
</ul>

<aside class="sidenote">另外：我也喜欢烘焙，所以这里也会记一些我的方子。</aside>

## 联系方式

- GitHub: [@reneezhu](https://github.com/reneezhu)
- Email: [reneezhu1994@gmail.com](mailto:reneezhu1994@gmail.com)

</div>
