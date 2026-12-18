import {WorkerEntrypoint} from 'cloudflare:workers';
import original from './gateway.js';
import {media,serviceMedia} from './media.mjs';
export {dirName,forgetEtags,originVar,splitPath,weights} from './gateway.js';
export default {
 async fetch(req,env,ctx){
  const url=new URL(req.url);
  if(!['video.gialabs.sh','encoders.gialabs.sh'].includes(url.hostname))return original.fetch(req,env,ctx);
  try {
   return await media(req,env,original);
  } catch {
   return Response.json({error:'service_unavailable'},{status:502,headers:{'Cache-Control':'no-store'}});
  }
 }
};


// These classes are not reachable over public HTTP. Configure only trusted
// same-account service bindings; the default fetch never honors this header.
export class StudioMediaService extends WorkerEntrypoint {
 async fetch(req){try{return await serviceMedia(req,this.env,'studio')}catch{return Response.json({error:'service_unavailable'},{status:502})}}
}
export class McpMediaService extends WorkerEntrypoint {
 async fetch(req){try{return await serviceMedia(req,this.env,'mcp:'+req.headers.get('X-Gia-Media-Tenant'))}catch{return Response.json({error:'service_unavailable'},{status:502})}}
}
