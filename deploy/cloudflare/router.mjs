import original from './gateway.js';
import {media} from './media.mjs';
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
