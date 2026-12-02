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
  const table=document.createElement('table');
  const caption=table.createCaption();caption.textContent=data.caption;
  const head=table.createTHead().insertRow();
  data.headers.forEach(text=>{const th=document.createElement('th');th.scope='col';th.textContent=text;head.append(th)});
  const body=table.createTBody();
  data.rows.forEach((row,i)=>{const tr=body.insertRow();if(data.ownRows.includes(i))tr.classList.add('ours');if(data.divider===i)tr.classList.add('divider');
    row.forEach((text,j)=>{const cell=document.createElement(j?'td':'th');if(!j)cell.scope='row';if(data.best?.some(([r,c])=>r===i&&c===j)){const strong=document.createElement('strong');strong.textContent=text;cell.append(strong)}else cell.textContent=text;tr.append(cell)})});
  document.querySelector('[data-table="'+key+'"]').append(table);
}
const tabs=[...document.querySelectorAll('[role="tab"]')];
function activateTab(tab){for(const item of tabs){const selected=item===tab;item.setAttribute('aria-selected',String(selected));item.tabIndex=selected?0:-1;document.getElementById(item.getAttribute('aria-controls')).hidden=!selected}}
tabs.forEach((tab,index)=>{tab.addEventListener('click',()=>activateTab(tab));tab.addEventListener('keydown',event=>{let next;if(event.key==='ArrowRight')next=(index+1)%tabs.length;if(event.key==='ArrowLeft')next=(index-1+tabs.length)%tabs.length;if(event.key==='Home')next=0;if(event.key==='End')next=tabs.length-1;if(next!==undefined){event.preventDefault();activateTab(tabs[next]);tabs[next].focus()}})});
const copyButton=document.getElementById('copy-citation');
copyButton.addEventListener('click',async()=>{
  const text=document.getElementById('bibtex').textContent.trim(),status=document.getElementById('copy-status');
  try{if(!navigator.clipboard)throw new Error('Clipboard unavailable');await navigator.clipboard.writeText(text);status.textContent='BibTeX copied to clipboard.';copyButton.textContent='Copied';setTimeout(()=>{copyButton.textContent='Copy BibTeX'},2200)}
  catch{const selection=window.getSelection(),range=document.createRange();range.selectNodeContents(document.getElementById('bibtex'));selection.removeAllRanges();selection.addRange(range);status.textContent='Citation selected. Press Ctrl+C or ⌘C to copy.'}
});
if('IntersectionObserver'in window){const links=[...document.querySelectorAll('.nav-links a')];const observer=new IntersectionObserver(entries=>{entries.forEach(entry=>{if(entry.isIntersecting)links.forEach(link=>{if(link.hash==='#'+entry.target.id)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current')})})},{rootMargin:'-15% 0px -65% 0px',threshold:0});links.forEach(link=>{const section=document.querySelector(link.hash);if(section)observer.observe(section)})}

