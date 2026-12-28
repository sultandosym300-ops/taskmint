// Release verification uses separate temporary local engines for each suite.
// This retains production registration throttling and isolates saved research.
import {spawn} from 'node:child_process';
import {createServer} from 'node:net';
import {mkdtemp,access} from 'node:fs/promises';
import {createWriteStream} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('../',import.meta.url));
const frontend=path.join(root,'frontend');
const evidence=await mkdtemp(path.join(tmpdir(),'taskmint-browser-release-'));
let python=process.env.TASKMINT_PYTHON||path.join(root,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python');
try{await access(python);}catch{python=process.env.TASKMINT_PYTHON||(process.platform==='win32'?'python':'python3');}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function freePort(){const server=createServer();await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));const port=server.address().port;await new Promise(resolve=>server.close(resolve));return port;}
async function stop(child){if(child.exitCode!==null)return;if(process.platform==='win32'){await new Promise(resolve=>{const killer=spawn('taskkill.exe',['/PID',String(child.pid),'/T','/F'],{windowsHide:true,stdio:'ignore'});killer.once('exit',resolve);killer.once('error',resolve);});}else child.kill('SIGTERM');}
for(const [suite,files] of [['regression',['demo.spec.ts','taskmint.spec.ts','benchmark.spec.ts','scientist.spec.ts','research-sessions.spec.ts']],['platform',['platform10.spec.ts','presentation-resolution.spec.ts']]]){
 const port=await freePort();
 const serverLog=createWriteStream(path.join(evidence,suite+'-server.log'));
 const server=spawn(python,['-m','uvicorn','backend.main:app','--host','127.0.0.1','--port',String(port)],{cwd:root,env:{...process.env,TASKMINT_DB:path.join(evidence,suite+'.sqlite3')},windowsHide:true,stdio:['ignore','pipe','pipe']});
 let startupError;server.once('error',error=>{startupError=error;});server.stdout.pipe(serverLog,{end:false});server.stderr.pipe(serverLog,{end:false});
 try{
  const url='http://127.0.0.1:'+port;let ready=false;
  for(let i=0;i<100;i++){if(startupError)throw startupError;if(server.exitCode!==null)throw Error('Local verification engine exited before becoming ready');try{const response=await fetch(url+'/api/v1/health',{signal:AbortSignal.timeout(600)});if(response.ok){ready=true;break;}}catch{}await delay(300);}
  if(!ready)throw Error('Local verification engine did not become ready');
  const log=createWriteStream(path.join(evidence,suite+'-tests.log'));
  const test=spawn(process.execPath,[path.join(frontend,'node_modules/@playwright/test/cli.js'),'test',...files.map(f=>'tests/'+f),'--workers=1','--output='+path.join(evidence,suite+'-artifacts')],{cwd:frontend,env:{...process.env,TASKMINT_URL:url},windowsHide:true,stdio:['ignore','pipe','pipe']});
  test.stdout.pipe(process.stdout);test.stderr.pipe(process.stderr);test.stdout.pipe(log,{end:false});test.stderr.pipe(log,{end:false});
  const code=await new Promise((resolve,reject)=>{test.once('close',resolve);test.once('error',reject);});log.end();
  if(code!==0)throw Error(suite+' browser suite failed; evidence: '+evidence);
 }finally{await stop(server);server.stdout.unpipe(serverLog);server.stderr.unpipe(serverLog);serverLog.end();}
}
console.log('Release browser suites passed. Temporary databases and evidence retained at '+evidence);
