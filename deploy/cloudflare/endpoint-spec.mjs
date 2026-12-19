// Pure RunPod endpoint definitions. Keep returned objects server side.
import {mac} from './media.mjs';
const volume='bz0ofkfx45';
const names={fastwan:'gia-fastwan-wgpu',h3:'gia-h3-local',longlive:'gia-longlive-wgpu',ltx:'gia-ltx-local'};
const repos={fastwan:'fastwan-rs',h3:'h3-rs',longlive:'longlive-rs',ltx:'ltx-rs'};
export async function spec(env,kind,digest,registry){
 const image='ghcr.io/zaitrarrio/'+repos[kind]+'@sha256:'+digest;
 const cfg={name:names[kind],type:'LOAD_BALANCER',image,workers:{min:0,max:1,idleTimeout:5,initTimeout:1200},timeout:900000,
  flashboot:'FLASHBOOT',scaling:{type:'REQUEST_COUNT',requestCount:1},...(registry?{registry}:{})};
 if(kind==='longlive')return {...cfg,disk:24,type:'QUEUE',timeout:1800000,scaling:{type:'QUEUE_DELAY',queueDelay:4},
   gpu:{pools:['BLACKWELL_96'],count:1},mounts:{network:[{volumeId:volume}]},dataCenterIds:['EU-RO-1'],
   env:{NVIDIA_DRIVER_CAPABILITIES:'graphics,compute,utility',WGPU_BACKEND:'vulkan',LONGLIVE_MODEL_DIR:'/runpod-volume/weights/longlive-rs',LONGLIVE_WEIGHTS_TOKEN:await mac(env.GIA_MODEL_SECRET,'longlive')}};
 if(kind==='ltx')return {...cfg,disk:12,ports:['8080/http'],dataCenterIds:['EU-RO-1'],mounts:{network:[{volumeId:volume}]},gpu:{pools:['BLACKWELL_96'],count:1,minCudaVersion:'12.8'},
   env:{PORT:'8080',PORT_HEALTH:'8080',LTX_TEXT_RESIDENT:'1',MODEL_DIR:'/runpod-volume/weights/ltx25-int8',GIA_TOKEN:await mac(env.GIA_MODEL_SECRET,'ltx')}};
 if(kind==='fastwan')return {...cfg,disk:12,ports:['8080/http'],dataCenterIds:['EU-RO-1'],mounts:{network:[{volumeId:volume}]},gpu:{pools:['ADA_24','AMPERE_48'],count:1},
   env:{PORT:'8080',PORT_HEALTH:'8080',FASTWAN_UMT5_DIR:'/runpod-volume/weights/gia-text/umt5-xxl_wan_v1',GIA_WORKER_TOKEN:await mac(env.GIA_MODEL_SECRET,'fastwan'),NVIDIA_DRIVER_CAPABILITIES:'graphics,compute,utility',WGPU_BACKEND:'vulkan'}};
 if(kind==='h3')return {...cfg,disk:180,ports:['8080/http'],dataCenterIds:['EU-RO-1'],mounts:{network:[{volumeId:volume}]},gpu:{pools:['BLACKWELL_96'],count:1,minCudaVersion:'12.8'},
   env:{PORT:'8080',PORT_HEALTH:'8080',H3_VOLUME:'/runpod-volume',H3_MODEL:'fasth3-v2',GIA_TOKEN:await mac(env.GIA_MODEL_SECRET,'h3')}};
 throw Error('bad runtime');
}
