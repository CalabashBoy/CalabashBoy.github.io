---
layout: home
title: 首页
---

# 欢迎来到我的技术博客

这里记录我在 AI、大模型、工程领域的学习与实践。

## 最新文章

{% for post in site.posts limit:5 %}
- [{{ post.title }}]({{ post.url | relative_url }}) - {{ post.date | date: "%Y-%m-%d" }}
{% endfor %}

[查看全部文章](./posts)
