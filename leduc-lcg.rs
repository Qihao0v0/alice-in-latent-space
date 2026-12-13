static mut OBS:[i32;4096]=[0;4096];
static mut OUT:[u32;65536]=[0;65536];
#[no_mangle] pub fn obs()->*mut i32{&raw mut OBS as *mut i32}
#[no_mangle] pub fn out()->*mut u32{&raw mut OUT as *mut u32}
fn next(x:u32)->u32{x.wrapping_mul(1664525).wrapping_add(1013904223)}
#[no_mangle]
pub unsafe fn scan(n:usize,start:u32,count:u32,step:u32)->usize{
 let mut size=0;
 let mut seed=start;
 'outer: for _ in 0..count {
  let mut x=seed;
  seed=seed.wrapping_add(step);
  for i in 0..n {
   x=next(x);
   let a=(x%6) as i32;
   let u=OBS[3*i];
   if u>=0 && u!=a {continue 'outer}
   x=next(x);
   let v=OBS[3*i+1];
   let t=(x%5) as i32;
   let b=t+(t>=a) as i32;
   if v>=0 && v!=b {continue 'outer}
   let c=OBS[3*i+2];
   if c>=0{
    x=next(x);
    if c-(a<c) as i32-(b<c) as i32!=(x%4) as i32{continue 'outer}
   }
  }
  OUT[size]=x;
  size+=1;
 }
 size
}
