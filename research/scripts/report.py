"""Run from the project root after postprocess_eval.py."""
from pathlib import Path
from base64 import b64encode
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

out = Path('analysis')
out.mkdir(exist_ok=True)
df = pd.read_csv('work/postproc_per_image.csv', dtype={'image':str})
keys = ['set','image','model']
metrics = ['psnr','ssim','lpips','worse_fraction']
assert not df.duplicated(keys+['variant']).any()
assert np.isfinite(df[metrics]).all().all()
counts = df.groupby(['set','image','model','variant']).size().unstack(['model','variant'])
assert counts.eq(1).all().all()
models = list(df.model.unique())
base = df.query("variant=='sr'").set_index(keys)[metrics]
paired = df.join(base.add_suffix('_sr'), on=keys)
for k in metrics:
    paired['delta_'+k] = paired[k]-paired[k+'_sr']
paired['psnr_win_pct'] = 100*(paired.delta_psnr>0)
paired['worse_pct'] = 100*paired.worse_fraction
paired['delta_worse_pp'] = 100*paired.delta_worse_fraction
cols = metrics[:3]+['worse_pct','delta_psnr','delta_ssim','delta_lpips','delta_worse_pp','psnr_win_pct']
summary = paired.groupby(['model','variant'])[cols].mean()
byset = paired.groupby(['set','model','variant'])[cols].mean()
raw = summary.xs('sr',level=1)[cols[:4]].copy()
raw.loc['bicubic'] = summary.xs('bicubic',level=1).iloc[0,:4]
raw = raw.sort_values('psnr',ascending=False)
for name,table in [('models',raw),('variants',summary),('by_dataset',byset)]:
    table.to_csv(out/f'{name}.csv',float_format='%.7f')
print(raw,summary.xs('ours_ibp',level=1).to_string(),sep='\n')
print(base.groupby(['set','model']).size())
names = {'swinir':'SwinIR','edsr':'EDSR','swinir_gan':'SwinIR GAN','realesrgan':'Real-ESRGAN','bicubic':'Bicubic'}
def save(fig,name):
    path = out/f'{name}.png'
    fig.savefig(path,dpi=160,bbox_inches='tight')
    plt.close(fig)
    return '<img alt="'+name+'" src="data:image/png;base64,'+b64encode(path.read_bytes()).decode()+'">'
fig,axes = plt.subplots(1,3,figsize=(11,3),layout='constrained',sharey=True)
for ax,k,title in zip(axes,cols,['PSNR, дБ ↑','SSIM ↑','LPIPS ↓']):
    vals = raw[k]
    best = vals.idxmin() if k=='lpips' else vals.idxmax()
    ax.barh(raw.rename(index=names).index,vals,color=['#008474' if i==best else '#456584' for i in vals.index])
    ax.bar_label(ax.containers[0],fmt='%.3f',padding=4)
    ax.set_xlim(0,vals.max()*1.35)
    ax.set_title(title)
    ax.spines[:].set_visible(False)
axes[0].invert_yaxis()
first = save(fig,'quality')
fig,axes = plt.subplots(1,3,figsize=(12,5),layout='constrained',sharey=True)
variants = ['global_blend','variance_replace','ibp','ours','ours_ibp']
for ax,k,title in zip(axes,['delta_psnr','delta_lpips','delta_worse_pp'],['Δ PSNR, дБ ↑','Δ LPIPS ↓','Δ площади ухудшения, п. п. ↓']):
    for i,(v,c) in enumerate(zip(variants,['#48658d','#9462a1','#db902e','#36a7ac','#006555'])):
        ax.barh(np.arange(len(models))+(i-2)*.15,summary.xs(v,level=1).loc[models,k],height=.14,color=c,label=v)
    ax.set_yticks(range(len(models)),[names[m] for m in models])
    ax.axvline(0,color='#344252',lw=.8)
    ax.set_title(title)
    ax.spines[:].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.1),ncol=5,frameon=False)
second = save(fig,'effects')
def render(t):
    return t.to_html(float_format=lambda x:f'{x:.5f}',border=0)
sizes = counts.groupby(level=0).size()
report = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Сверхразрешение ×4</title>
<style>body{{max-width:1120px;margin:4% auto;padding:0 2%;font:17px/1.55 system-ui;color:#19344a}}img{{width:100%}}h2{{margin-top:2em;color:#006555}}table{{font-size:13px;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{padding:5px;border-bottom:1px solid #dae5eb;text-align:right}}tr:hover{{background:#eef8f7}}div,details{{overflow:auto}}summary{{cursor:pointer}}</style>
<h1>Сверхразрешение ×4 · Что даёт постобработка?</h1>
<p>{len(counts)} изображений · {', '.join(f'{s} ({n})' for s,n in sizes.items())}. Каждое изображение имеет одинаковый вес. DIV2K_val использован для обучения и подбора параметров. Все сравнения выполнены по work/postproc_per_image.csv. Авторазметка фрагментов в расчётах не используется.</p>
<h2>1. Исходное качество</h2>
<p>По PSNR лидирует {names[raw.psnr.idxmax()]}, по SSIM — {names[raw.ssim.idxmax()]}. Минимальное перцептивное расстояние LPIPS у {names[raw.lpips.idxmin()]}. PSNR и SSIM рассчитаны по яркости с отступом 4 пикселя от краёв. Для LPIPS использована AlexNet.</p>
{first}{render(raw)}
<h2>2. Изменения относительно исходной модели</h2>
<p>sr — исходный результат, global_blend — смешивание с бикубической интерполяцией по всему кадру, variance_replace — замена по локальной дисперсии, ibp — обратная проекция, ours — смешивание по карте достоверности, ours_ibp — смешивание с последующей обратной проекцией.</p>
{second}
<p>worse_pct — процент площади, где средняя абсолютная ошибка RGB в окне 9×9 превышает ошибку бикубической интерполяции более чем на 0,02 при диапазоне [0, 1]. Для самой интерполяции показатель равен нулю по определению. Δ площади дана в процентных пунктах. psnr_win_pct показывает долю изображений с ростом PSNR.</p>
<div>{render(summary)}</div><h2>3. Выводы по моделям</h2>"""
for m in models:
    block = summary.loc[m]
    x = block.loc['ours_ibp']
    diff = x-block.loc['ibp']
    report += f"""<h3>{names[m]}</h3><p>После комбинированной обработки PSNR изменился на {x.delta_psnr:+.4f} дБ, SSIM на {x.delta_ssim:+.5f}, LPIPS на {x.delta_lpips:+.5f}. Площадь ухудшения изменилась с {block.loc['sr','worse_pct']:.4f}% до {x.worse_pct:.4f}%. Добавление адаптивного смешивания к одной обратной проекции изменило PSNR на {diff.psnr:+.5f} дБ и LPIPS на {diff.lpips:+.5f}.</p>
    <details><summary>По наборам данных · {names[m]}</summary>{render(byset.xs(m,level='model'))}</details>"""
report += '<p>Результаты характеризуют выбранные тестовые изображения. Площадь локального ухудшения не измеряет частоту визуально заметных артефактов. Для такого вывода потребуется независимая визуальная оценка.</p></html>'
(out/'report.html').write_text(report,encoding='utf-8')
