const models=[
  {label:'Busy Bunny 5',href:'playground.html'},
  {label:'Four!',href:'four.html'},
  {label:"Laplace's Princess",href:'laplace.html'},
]
for(const m of models){
  const a=document.createElement('a')
  a.href=m.href
  if(a.pathname===location.pathname)a.setAttribute('aria-current','page')
  a.textContent='» '+m.label
  document.querySelector('#models').append(a)
}
