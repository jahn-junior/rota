Apply the editing plan to the documentation.

Read the full plan at {{ output }}/plan.md, then edit the pages under
{{ output }} surgically - the smallest change that satisfies each plan item.
Do not create new pages. Do not touch plan.md.

{% if context.reviewer %}
Your previous pass was marked invalid by the reviewer. Their report:

{{ context.reviewer.reason }}

Fix those issues before anything else.
{% endif %}

Plan summary:
{{ context.surveyor }}
