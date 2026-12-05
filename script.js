const resultData = {
nc: {caption: 'Node classification · mean ± population SD (%) over ten seeds', headers: ['Model','Disease · Macro-F1','Airport · Acc.','Cora · Acc.','Citeseer · Acc.','PubMed · Acc.'], rows: [
['GCN','79.57 ± 3.65','83.87 ± 2.32','78.67 ± 1.74','68.97 ± 1.25','71.55 ± 1.37'],
['GAT','78.31 ± 4.81','85.61 ± 2.07','79.39 ± 1.23','68.86 ± 1.26','76.02 ± 1.48'],
['HGCN','81.75 ± 5.77','83.81 ± 2.16','79.58 ± 0.85','67.07 ± 1.02','76.35 ± 0.46'],
['Hypformer','78.98 ± 3.95','92.49 ± 1.27','72.34 ± 1.67','64.98 ± 1.12','71.62 ± 1.40'],
['Euclidean Transformer','90.49 ± 2.43','92.15 ± 1.94','76.58 ± 1.16','66.48 ± 1.40','75.31 ± 0.75'],
['BusemannFormer-LD','92.66 ± 3.16','91.53 ± 1.40','80.94 ± 0.73','69.19 ± 0.96','78.48 ± 0.48']
], ownRows:[5], best: [[5,1],[3,2],[5,3],[5,4],[5,5]]},
lp: {caption:'Link prediction · test ROC-AUC (%)', headers:['Model','Disease','Airport','PubMed','Cora'], rows:[
['GCN','81.24 ± 0.68','89.3 ± 0.4','91.1 ± 0.5','90.4 ± 0.2'],
['GAT','76.37 ± 1.19','90.5 ± 0.3','91.2 ± 0.1','93.7 ± 0.1'],
['HGCN','90.8 ± 0.3','96.4 ± 0.1','96.3 ± 0.0','92.9 ± 0.1'],
['HBNN','84.90 ± 0.89','94.88 ± 0.39','94.39 ± 0.27','91.42 ± 0.68'],
['BusemannFormer-LD · directed','89.99 ± 1.91','93.01 ± 0.42','91.92 ± 0.30','89.00 ± 0.85'],
['BusemannFormer-LD · bidirectional','90.16 ± 1.52','93.06 ± 0.57','90.71 ± 0.43','90.19 ± 0.49']
], ownRows:[4,5]}
};
for(const [key,data] of Object.entries(resultData)){
  if(key!=='nc')continue;
  const host=document.getElementById('result-highlights');
  if(!host)continue;
  // Select benchmarks, not a weaker comparator: use the highest-mean baseline
  // among every non-BusemannFormer model evaluated in the paper on each task.
  for(const column of [1,5,3]){
    const [dataset,metricLabel]=data.headers[column].split(' · ');
    const metric=metricLabel==='Acc.'?'Accuracy':'Macro-F1';
    const ownRow=data.rows[data.ownRows[0]];
    const baseline=data.rows.filter((_,i)=>!data.ownRows.includes(i))
      .reduce((best,row)=>parseFloat(row[column])>parseFloat(best[column])?row:best);
    const parse=value=>value.split(' ± ').map(Number);
    const [ownMean,ownSD]=parse(ownRow[column]);
    const [baseMean,baseSD]=parse(baseline[column]);
    const gain=(ownMean-baseMean).toFixed(2);
    const slug=dataset.toLowerCase();
    const article=document.createElement('article');
    article.className='result-highlight';
    article.dataset.dataset=dataset;
    article.dataset.gain=gain;
    article.setAttribute('aria-labelledby',`highlight-${slug}`);
    const x=value=>20+(value-70)/30*310;
    const whisker=(mean,sd,y,kind)=>`<g class="plot-${kind}"><line x1="${x(mean-sd)}" y1="${y}" x2="${x(mean+sd)}" y2="${y}"/><line x1="${x(mean-sd)}" y1="${y-5}" x2="${x(mean-sd)}" y2="${y+5}"/><line x1="${x(mean+sd)}" y1="${y-5}" x2="${x(mean+sd)}" y2="${y+5}"/>${kind==='ours'?`<circle cx="${x(mean)}" cy="${y}" r="5.5"/>`:`<rect x="${x(mean)-5}" y="${y-5}" width="10" height="10"/>`}</g>`;
    const description=`${dataset}, ${metric}. BusemannFormer-LD: ${ownMean.toFixed(2)} ± ${ownSD.toFixed(2)} percent. Strongest evaluated baseline, ${baseline[0]}: ${baseMean.toFixed(2)} ± ${baseSD.toFixed(2)} percent. Mean gain: ${gain} percentage points. Whiskers show one population standard deviation over ten runs. Score axis spans 70 to 100 percent; it does not start at zero.`;
    article.innerHTML=`<div class="highlight-heading"><h3 id="highlight-${slug}">${dataset}</h3><p class="highlight-metric">${metric}</p><p class="highlight-gain">+${gain}<span> pp</span></p><p class="highlight-gain-note">higher mean score</p></div>
      <figure class="highlight-plot"><svg viewBox="0 0 350 232" role="img" aria-labelledby="plot-title-${slug} plot-desc-${slug}" xmlns="http://www.w3.org/2000/svg"><title id="plot-title-${slug}">${dataset}: +${gain} percentage points</title><desc id="plot-desc-${slug}">${description}</desc>
      <g class="plot-grid">${[70,80,90,100].map(tick=>`<line x1="${x(tick)}" y1="44" x2="${x(tick)}" y2="164"/>`).join('')}</g>
      <line class="plot-connector" x1="${x(baseMean)}" y1="61" x2="${x(ownMean)}" y2="143"/>
      <text class="plot-baseline-label" x="20" y="26">${baseline[0]}</text><text class="plot-mean plot-baseline-label" x="330" y="26" text-anchor="end">${baseMean.toFixed(2)}%</text>
      ${whisker(baseMean,baseSD,61,'baseline')}
      <text class="plot-ours-label" x="20" y="108">BusemannFormer-LD</text><text class="plot-mean plot-ours-label" x="330" y="108" text-anchor="end">${ownMean.toFixed(2)}%</text>
      ${whisker(ownMean,ownSD,143,'ours')}
      <g class="plot-axis">${[70,80,90,100].map(tick=>`<text x="${x(tick)}" y="187" text-anchor="middle">${tick}</text>`).join('')}</g>
      <text class="plot-axis-label" x="175" y="222" text-anchor="middle">Score (%) · axis 70–100</text></svg></figure>`;
    host.append(article);
  }
}
const copyButton=document.getElementById('copy-citation');
copyButton.addEventListener('click',async()=>{
  const text=document.getElementById('bibtex').textContent.trim(),status=document.getElementById('copy-status');
  try{if(!navigator.clipboard)throw new Error('Clipboard unavailable');await navigator.clipboard.writeText(text);status.textContent='BibTeX copied to clipboard.';copyButton.textContent='Copied';setTimeout(()=>{copyButton.textContent='Copy BibTeX'},2200)}
  catch{const selection=window.getSelection(),range=document.createRange();range.selectNodeContents(document.getElementById('bibtex'));selection.removeAllRanges();selection.addRange(range);status.textContent='Citation selected. Press Ctrl+C or ⌘C to copy.'}
});
if('IntersectionObserver'in window){const links=[...document.querySelectorAll('.nav-links a')];const observer=new IntersectionObserver(entries=>{entries.forEach(entry=>{if(entry.isIntersecting)links.forEach(link=>{if(link.hash==='#'+entry.target.id)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current')})})},{rootMargin:'-15% 0px -65% 0px',threshold:0});links.forEach(link=>{const section=document.querySelector(link.hash);if(section)observer.observe(section)})}

