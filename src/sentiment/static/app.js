const $=id=>document.getElementById(id);
const pt=new Intl.NumberFormat("pt-BR");
const pct=n=>(100*n).toFixed(1).replace(".",",")+"%";
const labels={majority:"Majoritário",lexical:"Léxico",tfidf_nb:"TF-IDF + NB",tfidf_logreg:"TF-IDF + LR",word_char_logreg:"Word + char LR",lsa_logreg:"LSA + LR"};
function row(parent,name,value,display,color){
  const el=document.createElement("div");el.className="barrow";
  const title=document.createElement("span");title.textContent=name;
  const track=document.createElement("div");track.className="track";
  const fill=document.createElement("div");fill.className="fill";fill.style.width=Math.max(0,Math.min(100,value*100))+"%";if(color)fill.style.background=color;track.append(fill);
  const val=document.createElement("strong");val.textContent=display;
  el.append(title,track,val);parent.append(el);
}
async function request(url,body){
  const r=await fetch(url,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});
  if(!r.ok)throw new Error("Entrada inválida ou serviço indisponível ("+r.status+").");
  return r.json();
}
const colors={positivo:"#40d3b2",neutro:"#edc16d",negativo:"#ff8787"};
async function metrics(){
  try{
    const m=await request("/api/metrics");
    $("status").textContent="● Modelo online";
    $("train").textContent=pt.format(m.split.train);
    $("f1").textContent=pct(m.test.macro_f1);$("accuracy").textContent=pct(m.test.accuracy);
    $("model").textContent=labels[m.selected_model]||m.selected_model;
    Object.entries(m.validation).sort((a,b)=>b[1].macro_f1-a[1].macro_f1).forEach(([k,v])=>row($("comparison"),labels[k]||k,v.macro_f1,pct(v.macro_f1)));
    Object.entries(m.split.class_distribution.test).forEach(([k,v])=>row($("distribution"),k,v/m.split.test,pt.format(v),colors[k]));
  }catch(e){$("status").textContent="Modelo indisponível";}
}
function updateLength(){$("length").textContent=$("review").value.length+"/2000";}
$("review").addEventListener("input",updateLength);
document.querySelectorAll(".example").forEach(b=>b.addEventListener("click",()=>{$("review").value=b.dataset.text;updateLength();}));
$("run").addEventListener("click",async()=>{
  $("error").textContent="";$("run").disabled=true;
  try{
    const r=await request("/api/predict",{text:$("review").value});
    $("empty").hidden=true;$("out").hidden=false;$("label").textContent=r.label;$("label").style.color=colors[r.label];
    $("confidence").textContent=pct(r.confidence);$("bars").replaceChildren();
    Object.entries(r.probabilities).forEach(([k,v])=>row($("bars"),k,v,pct(v),colors[k]));
    $("flag").textContent=r.review_required?"Revisão humana recomendada (confiança abaixo do limiar).":"Confiança acima do limiar operacional; não garante acerto.";
    $("terms").replaceChildren();r.supporting_terms.forEach(t=>{const s=document.createElement("span");s.textContent=t.term;$("terms").append(s);});
    if(!r.supporting_terms.length)$("terms").textContent="Sem termos individuais destacados.";
  }catch(e){$("error").textContent=e.message;}finally{$("run").disabled=false;}
});
$("batchRun").addEventListener("click",async()=>{
  $("batchRun").disabled=true;
  try{
    const texts=$("batch").value.split(/\r?\n/).filter(t=>t.trim());
    const r=await request("/api/batch",{texts});
    $("batchResult").textContent=Object.entries(r.distribution).map(([k,v])=>k+": "+v).join(" · ")+" · revisão: "+r.needs_review;
  }catch(e){$("batchResult").textContent=e.message;}finally{$("batchRun").disabled=false;}
});
updateLength();metrics();
