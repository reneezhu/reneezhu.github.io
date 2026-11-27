---
title: Recipes
title_zh: 食谱
permalink: /recipes/
---

# {% include t.html en="Recipes" zh="食谱" %}

<p class="hero-intro">{% include t.html en="Baking recipes. Every recipe page lets you rescale the batch, and calories and macros update automatically." zh="烘焙方子。每个食谱页面都可以调整份量，热量和营养素会自动重新计算。" %}</p>

<div class="card-grid">
{% for r in site.recipes %}{% include recipe-card.html recipe=r %}{% endfor %}
</div>
