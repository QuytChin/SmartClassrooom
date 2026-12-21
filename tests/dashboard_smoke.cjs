// DOM-level smoke with synthetic API data; no browser/network/private records.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const html = fs.readFileSync('web/dashboard.html','utf8');
const nodes = new Map();
function element(id,tag='div') {
  return {id,tag,value:'',textContent:'',style:{},dataset:{},children:[],handlers:{},
    classList:{add(){},remove(){},toggle(){}},
    addEventListener(type,handler){this.handlers[type]=handler;},
    setAttribute(){},append(...items){this.children.push(...items);},appendChild(item){this.children.push(item);},
    replaceChildren(...items){this.children=items;},remove(){},click(){},focus(){},close(){},showModal(){},
    get innerHTML(){return this.html || '';},
    set innerHTML(value){
      this.html=value;
      if(this.tag==='select'){
        this.options=[...value.matchAll(/<option value="([^"]*)"[^>]*>(.*?)<\/option>/g)].map(m=>({value:m[1],textContent:m[2]}));
        this.value=this.options[0]?.value || '';
      }
    },
    get selectedOptions(){return this.options?.filter(o=>o.value===this.value) || [];}
  };
}
for (const m of html.matchAll(/<([\w-]+)[^>]*\bid="([^"]+)"/g)) nodes.set(m[2],element(m[2],m[1]));
const document={getElementById(id){assert(nodes.has(id),`Missing HTML element: ${id}`);return nodes.get(id);},
  querySelectorAll(){return [];},createElement(tag){return element('',tag);},body:element('body')};
const attendance=[{student_id:'S1',full_name:'An',checked_in_at:null,status:'Co phep',source:'',note:'Khám bệnh',inattentive_events:0,inattentive_seconds:0},
  {student_id:'S2',full_name:'Bình',checked_in_at:'2026-01-01 08:00:00',status:'Co mat',source:'mobile_1to1',inattentive_events:1,inattentive_seconds:8.5},
  {student_id:'S3',full_name:'Chi',checked_in_at:null,status:'Vang',source:'',note:'',inattentive_events:0,inattentive_seconds:0}];
const session={id:3,class_id:1,class_name:'A',is_open:false,started_at:'2026-01-01 08:00:00',ended_at:'2026-01-01 09:00:00',roster_origin:'snapshot'};
const fixture={session,attendance,classes:[{id:1,name:'A',member_count:3}],sessions:[session,{...session,id:2}],
  checked_in_count:1,total_registered:3,students:[],manual_requests:[],behavior_events:[],
  classroom:{camera_online:false,observed_count:0,person_count:0},checkin_url:'',deletion_jobs:[]};
const requests=[];
const context=vm.createContext({document,console,AbortController,URL,Date,
  setTimeout(){return 1;},clearTimeout(){},setInterval(){},
  location:{hash:'',replace(){}},history:{pushState(){}},
  window:{location:{replace(){}},addEventListener(){},scrollTo(){}},
  fetch:async(path,options={})=>{
    requests.push({path,options}); let body;
    if(path==='/api/auth/me') body={username:'teacher'};
    else if(path==='/api/dashboard') body=structuredClone(fixture);
    else if(path==='/api/classes/1/members') body=[];
    else if(path==='/api/sessions/2/roster') body=[{...attendance[2],full_name:'Lịch sử giữ nguyên'}];
    else if(options.method==='POST' || options.method==='PUT' || options.method==='DELETE') body={ok:true};
    else throw Error(`Unexpected request: ${path}`);
    return {ok:true,status:200,json:async()=>body};
  }
});
(async()=>{
  const script=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');
  await vm.runInContext(script,context);
  assert(nodes.get('attBody').innerHTML.includes('Có phép'));
  assert(nodes.get('attBody').innerHTML.includes('Vắng'));
  assert(nodes.get('attBody').innerHTML.includes('8.5s'));
  assert.equal(nodes.get('kpiChecked').textContent,'1/3');
  nodes.get('sessionHistory').value='2';
  await vm.runInContext('refreshDashboard()',context);
  assert(nodes.get('attBody').innerHTML.includes('Lịch sử giữ nguyên'));
  nodes.get('newClassName').value='B';
  await vm.runInContext('createClass()',context);
  assert(requests.some(r=>r.path==='/api/classes' && JSON.parse(r.options.body).name==='B'));
  console.log('Dashboard smoke OK: full roster, absence labels, event totals, history, create class.');
})().catch(error=>{console.error(error);process.exitCode=1;});
