"""Keyboard-first SSH-friendly terminal interface."""
import curses, json, os, textwrap, threading, time
from pathlib import Path
from . import core


class MenuCancelled(Exception):
    """Raised when the user backs out of an action menu."""


SECTION_HELP = {
    'Project':'Edit project rules and provider settings.',
    'Agents':'Set the overall agent limit and role split.',
    'Agent tools':'Choose which Domicile filesystem tools each model role can use.',
    'Provider profiles':'Choose a saved model and provider setup.',
    'Coordinator chat':'Chat with the coordinator and review proposed project changes.',
    'Sources':'Import JSONL or a Hugging Face dataset.',
    'Globals':'Edit shared banned phrases and generation instructions.',
    'Generation':'Prepare assignments, plan them, or resume generation.',
    'Validation':'Run checks, view reports, and prepare or resume model review and repair.',
    'Finished data':'Keep approved sets separate, then assemble selected sets.',
    'Contractions':'Create reviewable contraction proposals.',
    'Frequency':'Count common words and phrases in a dataset.',
    'Dataset stats':'Measure turn shape, response lengths, and configured quality targets.',
    'Tokenization':'Import tokenizers, count tokens, mix by token budget, and tokenize for training.',
    'Sample & diff':'Inspect random examples and compare revisions.',
    'Viewer':'Read a text, Markdown, JSON, or JSONL file.',
    'Export':'Export one validated dataset.',
    'Dataset card':'Create or inspect a dataset card.',
    'Runs':'Review progress, logs, provider settings, and run configuration.',
    'Quit':'Exit Wordfactory.',
}


def run(project):
    root=Path(project).resolve()
    if not (root/'project.json').exists(): raise ValueError('Project not found; run wordfactory init first')
    curses.wrapper(lambda screen: App(screen,root).loop())

class App:
    def __init__(self,screen,root):
        self.s=screen; self.root=root; self.choice=0; self.message='Choose a section. Use the action menus to explore each workflow.'
        self.worker=None; self.worker_result=None; self.worker_label=None
        self.sections=['Project','Agents','Agent tools','Provider profiles','Coordinator chat','Sources','Globals','Generation','Validation','Finished data','Contractions','Frequency','Dataset stats','Tokenization','Sample & diff','Viewer','Export','Dataset card','Runs','Quit']
        self._overview_cache=None; self._overview_time=0
        self.colors=False
        try:
            if curses.has_colors():
                curses.start_color()
                curses.use_default_colors()
                curses.init_pair(1,curses.COLOR_CYAN,-1)
                curses.init_pair(2,curses.COLOR_GREEN,-1)
                curses.init_pair(3,curses.COLOR_YELLOW,-1)
                self.colors=True
        except curses.error:
            self.colors=False
    def show(self,text): self.message=str(text)
    def start(self,label,fn,preflight=None):
        """Run a stage in a worker thread. preflight=(run,role) first checks that
        role's provider with one tiny request and stops early if it cannot work."""
        if self.worker and self.worker.is_alive(): raise ValueError('A stage is already running in this interface')
        self.worker_result=None; self.worker_label=label; core.STOP_REQUESTED.clear()
        def work():
            try:
                if preflight: core.run_preflight(*preflight)
                self.worker_result=f'{label}: {fn()}'
            except Exception as e: self.worker_result=f'{label} stopped: {type(e).__name__}: {e}'
        self.worker=threading.Thread(target=work,daemon=False); self.worker.start(); self.show(label+' running. Browse other screens; completion appears here. Press s to stop it.')
    def running(self): return bool(self.worker and self.worker.is_alive())
    def request_stop(self):
        if not self.running(): self.show('Nothing is running.'); return
        if core.STOP_REQUESTED.is_set(): self.show(f'Stop already requested for {self.worker_label}; waiting for in-flight requests to finish and save.'); return
        confirm=self.menu(f'Stop {self.worker_label}?',[
            (False,'Keep running'),
            (True,'Stop: submit no new work, let in-flight requests finish and save, then pause'),
        ],default=0)
        if confirm:
            core.STOP_REQUESTED.set()
            self.show(f'Stop requested for {self.worker_label}. In-flight requests finish and are saved (a slow call can take a few minutes); the run then pauses and can be resumed.')
        else: self.show(f'{self.worker_label} still running.')
    def confirm_provider(self,run,role):
        """Show which provider the run's own config will call for this role, and offer to change it first."""
        while True:
            current=core.run_providers(run).get(role)
            choice=self.menu(f'{role.title()} for this run will call: {core.provider_label(current)}',[
                ('go','Start with this provider'),
                ('change',"Change this run's provider first"),
            ],default=0)
            if choice=='go': return
            options=core.provider_options(self.root)
            selection=self.choose('Select configured provider',sorted(options)); self.show(core.switch_provider(self.root,run,role,selection))
    def prompt(self,label,default=''):
        h,w=self.s.getmaxyx(); self.s.move(h-2,0); self.s.clrtoeol(); self.s.addnstr(h-2,0,label+': ',w-2); curses.echo(); curses.curs_set(1); self.s.timeout(-1)
        try: v=self.s.getstr(h-2,min(len(label)+2,w-2),max(1,w-len(label)-4)).decode().strip()
        finally: curses.noecho(); curses.curs_set(0); self.s.timeout(250)
        return v or default
    def put(self,y,x,text,width,attr=0):
        if width<=0: return
        try: self.s.addnstr(y,x,str(text),width,attr)
        except curses.error: pass
    def menu(self,title,options,default=0):
        """Show selectable actions with arrows, Tab, Enter, or number shortcuts."""
        entries=[]
        for option in options:
            if isinstance(option,tuple): entries.append(option)
            else: entries.append((option,option))
        if not entries: raise ValueError('This menu has no actions')
        selected=min(max(0,default),len(entries)-1); top=0
        self.s.timeout(250)
        while True:
            self.s.erase(); h,w=self.s.getmaxyx(); height=max(1,h-7)
            if selected<top: top=selected
            if selected>=top+height: top=selected-height+1
            attr=curses.color_pair(1)|curses.A_BOLD if self.colors else curses.A_BOLD
            self.put(1,2,title,w-4,attr)
            self.put(2,2,'Choose an option',w-4,curses.A_DIM)
            for offset,(value,label) in enumerate(entries[top:top+height]):
                index=top+offset; y=4+offset
                choice_attr=curses.A_REVERSE|curses.A_BOLD if index==selected else 0
                self.put(y,4,f'[{index+1}]  {label}',w-8,choice_attr)
            footer='↑/↓ or Tab: move   Enter: choose   1–9: quick choose   Esc: back'
            self.put(h-2,1,footer,w-2,curses.A_DIM)
            self.s.refresh(); key=self.s.getch()
            if key in (27,ord('q')): raise MenuCancelled()
            if key in (curses.KEY_DOWN,9,ord('j')): selected=(selected+1)%len(entries)
            elif key in (curses.KEY_UP,curses.KEY_BTAB,ord('k')): selected=(selected-1)%len(entries)
            elif key==curses.KEY_HOME: selected=0
            elif key==curses.KEY_END: selected=len(entries)-1
            elif key in (10,13,curses.KEY_ENTER): return entries[selected][0]
            elif ord('1')<=key<=ord('9'):
                index=key-ord('1')
                if index<len(entries): return entries[index][0]
    def edit(self,path):
        curses.def_prog_mode(); curses.endwin()
        try: os.spawnvp(os.P_WAIT,os.environ.get('EDITOR','vi'),[os.environ.get('EDITOR','vi'),str(path)])
        finally: curses.reset_prog_mode(); self.s.refresh()
    def choose(self,label,paths):
        paths=list(paths); entries=['Enter a path…']+[str(p) for p in paths]; selected=0; top=0
        while True:
            self.s.erase(); h,w=self.s.getmaxyx(); height=max(1,h-3)
            if selected<top: top=selected
            if selected>=top+height: top=selected-height+1
            self.s.addnstr(0,0,label+'  ↑/↓ · Enter · Esc',w-1,curses.A_BOLD)
            for i,text in enumerate(entries[top:top+height]):
                self.s.addnstr(i+2,0,text,w-1,curses.A_REVERSE if top+i==selected else 0)
            self.s.refresh(); key=self.s.getch()
            if key in (27,ord('q')): raise MenuCancelled()
            if key in (curses.KEY_DOWN,9,ord('j')): selected=(selected+1)%len(entries)
            elif key in (curses.KEY_UP,curses.KEY_BTAB,ord('k')): selected=(selected-1)%len(entries)
            elif key in (10,13,curses.KEY_ENTER):
                if selected: return entries[selected]
                path=self.prompt('Path (blank or :q to cancel)')
                if path.strip().lower() in ('','q',':q','quit','cancel'): raise MenuCancelled()
                return path
    def data_file(self,include_finished=True):
        all_finished=list((self.root/'finished').glob('*.jsonl'))
        finished=all_finished if include_finished else []
        finished_hashes=set()
        for path in all_finished:
            meta=path.with_suffix('.finished.json')
            if meta.exists():
                try:
                    digest=core.read_json(meta).get('sha256')
                    if digest: finished_hashes.add(digest)
                except (OSError,json.JSONDecodeError): pass
        sources=[]
        for path in (self.root/'sources').glob('*.jsonl'):
            meta=path.with_suffix('.source.json')
            try: digest=core.read_json(meta).get('sha256') if meta.exists() else None
            except (OSError,json.JSONDecodeError): digest=None
            if digest not in finished_hashes: sources.append(path)
        paths=list((self.root/'exports').glob('*.jsonl'))+sources+list((self.root/'runs').glob('*/candidates.jsonl'))+list((self.root/'runs').glob('*/proposed.jsonl'))+finished
        return self.choose('Select data',sorted(paths,reverse=True))
    def choose_many(self,label,paths):
        entries=list(paths)
        if not entries: raise ValueError('No finished JSONL items are available')
        selected=set(); cursor=0; top=0
        while True:
            self.s.erase(); h,w=self.s.getmaxyx(); height=max(1,h-4)
            if cursor<top: top=cursor
            if cursor>=top+height: top=cursor-height+1
            self.s.addnstr(0,0,label+'  ↑/↓ · Space toggle · Enter accept · Esc cancel',w-1,curses.A_BOLD)
            for i,path in enumerate(entries[top:top+height]):
                index=top+i; mark='[x]' if index in selected else '[ ]'
                self.s.addnstr(i+2,0,mark+' '+str(path),w-1,curses.A_REVERSE if index==cursor else 0)
            self.s.refresh(); key=self.s.getch()
            if key in (27,ord('q')): raise MenuCancelled()
            if key in (curses.KEY_DOWN,ord('j')): cursor=min(len(entries)-1,cursor+1)
            elif key in (curses.KEY_UP,ord('k')): cursor=max(0,cursor-1)
            elif key==ord(' '):
                if cursor in selected: selected.remove(cursor)
                else: selected.add(cursor)
            elif key in (10,13,curses.KEY_ENTER):
                if not selected: raise ValueError('Select at least one finished item')
                return [entries[i] for i in sorted(selected)]
    def job(self,stage=None):
        paths=[]
        runs_root=self.root/'runs'
        runs_root.mkdir(parents=True,exist_ok=True)
        for path in runs_root.iterdir():
            if not path.is_dir(): continue
            if stage in ('generate','repair'):
                if not (path/'assignments.jsonl').exists(): continue
                kind=core.read_json(path/'job.json').get('kind') if (path/'job.json').exists() else None
                if stage=='repair' and kind!='repair' or stage=='generate' and kind in ('repair','review'): continue
            elif stage=='validate' and not (path/'findings.jsonl').exists(): continue
            elif stage=='reviewable' and not ((path/'candidates.jsonl').exists() or (path/'proposed.jsonl').exists() and (path/'job.json').exists() and core.read_json(path/'job.json').get('kind')=='repair'): continue
            paths.append(path)
        if not paths:
            messages={
                'generate':'No prepared generation runs exist yet.',
                'repair':'No prepared repair runs exist yet. Prepare repairs first.',
                'validate':'No completed validation runs exist yet.',
                'reviewable':'No prepared agent-review run exists. Prepare an agent-review run first.',
            }
            raise ValueError(messages.get(stage,'No runs exist in this project yet.'))
        selected=Path(self.choose('Select run',sorted(paths,reverse=True))).expanduser().resolve()
        if not selected.is_relative_to(runs_root.resolve()): raise ValueError('Select a run inside this project')
        if not selected.is_dir() or not (selected/'config.json').is_file(): raise ValueError('That path is not a complete Wordfactory run')
        if stage=='validate' and not (selected/'findings.jsonl').is_file(): raise ValueError('Select a completed validation run')
        if stage=='reviewable' and not ((selected/'candidates.jsonl').is_file() or (selected/'proposed.jsonl').is_file() and (selected/'job.json').is_file() and core.read_json(selected/'job.json').get('kind')=='repair'):
            raise ValueError('This run has no candidate data ready for agent review')
        if stage in ('generate','repair') and not (selected/'assignments.jsonl').is_file(): raise ValueError('This run has no prepared assignments')
        if stage=='repair' and (not (selected/'job.json').is_file() or core.read_json(selected/'job.json').get('kind')!='repair'):
            raise ValueError('Select a prepared repair run')
        return selected
    def view(self,path):
        p=Path(path); text=p.read_text(encoding='utf-8'); original=text.splitlines(); pos=0
        while True:
            self.s.erase(); h,w=self.s.getmaxyx(); lines=[part for line in original for part in (textwrap.wrap(line.expandtabs(4),width=max(1,w-1),replace_whitespace=False,drop_whitespace=False) or [''])]; self.s.addnstr(0,0,str(p)+'  ↑/↓ scroll · q back',w-1,curses.A_BOLD)
            for i,line in enumerate(lines[pos:pos+h-2],1): self.s.addnstr(i,0,line,w-1)
            self.s.refresh(); k=self.s.getch()
            if k in (ord('q'),27): break
            if k in (curses.KEY_DOWN,ord('j')): pos=min(max(0,len(lines)-1),pos+1)
            if k in (curses.KEY_UP,ord('k')): pos=max(0,pos-1)
            if k==curses.KEY_NPAGE: pos=min(max(0,len(lines)-1),pos+h-2)
            if k==curses.KEY_PPAGE: pos=max(0,pos-h+2)
    def chat_history(self):
        path=self.root/'conversations'/'coordinator'/'messages.jsonl'
        return list(core.rows(path)) if path.exists() else []
    def validation_stage(self):
        stages=core.config(self.root).get('validation_stages') or []
        options=[(None,'All configured stages')]
        if not isinstance(stages,list): raise ValueError('project.json validation_stages must be a list')
        for stage in stages:
            if not isinstance(stage,dict) or not isinstance(stage.get('name'),str) or not stage['name']:
                raise ValueError('Each validation stage needs a name')
            rules=stage.get('rules',[])
            summary=', '.join(str(rule) for rule in rules) if isinstance(rules,list) else 'invalid rules'
            options.append((stage['name'],f"{stage['name']}  ·  {summary}"))
        return self.menu('Choose validation stage',options)
    def chat_scope(self):
        try: settings=core.read_json(self.root/'project.json').get('coordinator_chat_context',{})
        except (OSError,json.JSONDecodeError): settings={}
        if settings.get('mode')=='generated_validation': return 'Generated data + validation results only · read-only'
        return 'Project settings and conversation only'
    def draw_chat(self,messages,buffer,cursor,scroll,waiting,status):
        h,w=self.s.getmaxyx(); self.s.erase()
        provider=core.config(self.root).get('roles',{}).get('coordinator',{}).get('provider',{})
        provider_name=' · '.join(str(x) for x in (provider.get('type','manual'),provider.get('model')) if x)
        title_attr=curses.color_pair(1)|curses.A_BOLD if self.colors else curses.A_BOLD
        self.put(0,2,'COORDINATOR CHAT',w-4,title_attr)
        self.put(1,2,f'{provider_name}  ·  {self.chat_scope()}',w-4,curses.A_DIM)
        self.put(2,1,'-'*(w-2),w-2,curses.A_DIM)
        input_label=h-4; divider=input_label-1; transcript_top=3
        self.put(divider,1,'-'*(w-2),w-2,curses.A_DIM)
        lines=[]
        for item in messages:
            role=item.get('role','system')
            label='YOU' if role=='user' else 'COORDINATOR' if role=='assistant' else str(role).upper()
            attr=(curses.color_pair(1)|curses.A_BOLD) if role=='user' and self.colors else (curses.color_pair(2)|curses.A_BOLD) if role=='assistant' and self.colors else curses.A_BOLD
            lines.append((label,attr))
            content=str(item.get('content',''))
            for paragraph in content.splitlines() or ['']:
                wrapped=textwrap.wrap(paragraph,width=max(1,w-8),replace_whitespace=False,drop_whitespace=True) or ['']
                lines.extend(('  '+part,0) for part in wrapped)
            lines.append(('',0))
        if waiting:
            lines.extend([('COORDINATOR',curses.color_pair(2)|curses.A_BOLD if self.colors else curses.A_BOLD),('  Thinking…',curses.A_DIM)])
        viewport=max(1,divider-transcript_top)
        start=max(0,len(lines)-viewport-scroll)
        visible=lines[start:start+viewport]
        for offset,(text,attr) in enumerate(visible): self.put(transcript_top+offset,3,text,w-6,attr)
        if not messages and not waiting: self.put(transcript_top,3,'No messages yet. Type below to start.',w-6,curses.A_DIM)
        self.put(input_label,2,'MESSAGE',w-4,title_attr)
        prefix='> '
        if waiting:
            self.put(input_label+1,2,'Coordinator is responding…',w-4,curses.A_DIM)
        else:
            available=max(1,w-len(prefix)-6)
            input_start=max(0,min(cursor-available+1,len(buffer)-available))
            shown=buffer[input_start:input_start+available]
            self.put(input_label+1,2,prefix+shown,w-4)
            try: self.s.move(input_label+1,min(w-2,4+cursor-input_start))
            except curses.error: pass
        status_attr=curses.color_pair(3) if self.colors and any(word in status.lower() for word in ('error','could not','failed')) else curses.A_DIM
        self.put(h-2,2,status,w-4,status_attr)
        self.put(h-1,1,'Enter: send   Esc: back   ↑/↓, PgUp/PgDn: scroll   Ctrl+U: clear   Ctrl+W: delete word',w-2,curses.A_DIM)
        self.s.refresh()
    def chatbox(self):
        history=self.chat_history(); displayed=list(history); buffer=''; cursor=0; scroll=0; waiting=False; status='Ready. Send a message to the configured coordinator.'
        curses.curs_set(1); self.s.timeout(250)
        while True:
            if waiting and self.worker and not self.worker.is_alive():
                result=self.worker_result or 'Coordinator returned without a response.'
                self.worker_result=None; waiting=False
                if ' paused: ' in result:
                    displayed=self.chat_history()
                    status='Response failed. Fix the provider or request, then try again.'
                else:
                    displayed=self.chat_history(); scroll=0; status='Response received.'; self._overview_time=0
            self.draw_chat(displayed,buffer,cursor,scroll,waiting,status)
            try: key=self.s.get_wch()
            except curses.error: continue
            if key in (27,'\x1b'):
                if waiting: status='Coordinator continues in the background. Reopen chat to see its response.'
                curses.curs_set(0); self._overview_time=0; return
            if key in (curses.KEY_PPAGE,): scroll=min(max(0,len(displayed)-1),scroll+max(3,(self.s.getmaxyx()[0]-8)//2)); continue
            if key in (curses.KEY_NPAGE,): scroll=max(0,scroll-max(3,(self.s.getmaxyx()[0]-8)//2)); continue
            if key in (curses.KEY_UP,): scroll=min(max(0,len(displayed)-1),scroll+1); continue
            if key in (curses.KEY_DOWN,): scroll=max(0,scroll-1); continue
            if waiting: continue
            if key in (10,13,curses.KEY_ENTER,'\n','\r'):
                message=buffer.strip()
                if not message: continue
                displayed.append({'role':'user','content':message}); buffer=''; cursor=0; scroll=0
                try:
                    from .coordinator_chat import ask
                    self.start('Coordinator chat',lambda:ask(self.root,message))
                    waiting=True; status='Coordinator is responding…'
                except Exception as e:
                    displayed.append({'role':'assistant','content':'I could not start the coordinator request. '+str(e)})
                    status='Request could not start.'
                continue
            if key in (curses.KEY_LEFT,): cursor=max(0,cursor-1); continue
            if key in (curses.KEY_RIGHT,): cursor=min(len(buffer),cursor+1); continue
            if key in (curses.KEY_HOME,1): cursor=0; continue
            if key in (curses.KEY_END,5): cursor=len(buffer); continue
            if key in (curses.KEY_BACKSPACE,127,8,'\x7f','\x08'):
                if cursor:
                    buffer=buffer[:cursor-1]+buffer[cursor:]; cursor-=1
                continue
            if key in (21,'\x15'):
                buffer=''; cursor=0; continue
            if key in (23,'\x17'):
                left=buffer[:cursor]; right=buffer[cursor:]; trimmed=left.rstrip(); boundary=trimmed.rfind(' ')
                cursor=boundary+1 if boundary>=0 else 0
                buffer=left[:cursor]+right
                continue
            if isinstance(key,str) and key.isprintable() and len(buffer)<100000:
                buffer=buffer[:cursor]+key+buffer[cursor:]; cursor+=len(key)
    def act(self):
        section=self.sections[self.choice]
        if section=='Quit':
            if self.running(): self.show('A stage is still running. Press s to stop it, or wait for it to finish.'); return True
            return False
        if section=='Project':
            which=self.menu('Project settings',[
                ('project','Edit project rules and dataset fields'),
                ('providers','Edit provider and role configuration'),
            ])
            self.edit(self.root/('config.json' if which=='providers' else 'project.json')); self.show('Settings saved for new runs.')
        elif section=='Agents':
            path=self.root/'config.json'; settings=core.read_json(path) if path.exists() else {}; cfg=core.config(self.root); current=cfg.get('agents',{}); maximum=int(self.prompt('Maximum agents',str(current.get('max_agents',4))))
            gen=self.prompt('Generation slots (blank = even split)',''); val=self.prompt('Validation slots (blank = even split)','')
            cfg['agents']={'max_agents':maximum}
            if gen: cfg['agents']['generation']=int(gen)
            if val: cfg['agents']['validation']=int(val)
            core.agent_limits(cfg); settings['agents']=cfg['agents']; core.dump(path,settings); self.show('Agent settings saved for new runs. Configure role providers in config.json.')
        elif section=='Agent tools':
            settings=core.read_json(self.root/'config.json')
            role=self.menu('Choose model role',[
                ('coordinator','Coordinator'),('generation','Generation'),('validation','Validation')])
            current=settings.get('roles',{}).get(role,{})
            current_phase=current.get('tools','readonly') if isinstance(current,dict) else 'readonly'
            phase=self.menu(f'{role.title()} filesystem access',[
                ('none','No Wordfactory tools'),
                ('readonly','Read, list, and search this assignment workspace'),
                ('write','Read/search plus write and edit within this assignment workspace'),
                ('sandbox','Write/edit plus argv-only Bash; host files read-only, no network'),
            ],default={'none':0,'readonly':1,'write':2,'sandbox':3}.get(current_phase,1))
            settings.setdefault('roles',{}).setdefault(role,{})['tools']=phase
            core.dump(self.root/'config.json',settings)
            scope=('File tools stay in each assignment workspace; Bash can read the host filesystem, but writes only in the workspace.'
                   if phase=='sandbox' else 'File access is limited to each assignment workspace.')
            self.show(f'{role.title()} tools set to {phase} for new runs. {scope}')
        elif section=='Provider profiles':
            action=self.menu('Provider profiles',[
                ('select','Choose a saved provider profile'),
                ('add','Add starter profiles'),
            ])
            if action=='add': self.show(core.install_presets(self.root))
            else:
                settings=core.read_json(self.root/'config.json'); names=sorted(settings.get('profiles',{})); profile=self.choose('Select provider profile',names)
                self.show(core.select_profile(self.root,profile))
        elif section=='Coordinator chat':
            action=self.menu('Coordinator chat',[
                ('message','Open chat'),
                ('proposal','Review a proposed change'),
                ('history','View conversation history'),
            ])
            if action=='message': self.chatbox()
            elif action=='history': self.view(self.root/'conversations'/'coordinator'/'messages.jsonl')
            elif action=='proposal':
                paths=sorted((self.root/'runs').glob('*/proposal.json'),reverse=True); proposal=Path(self.choose('Select proposal',paths))
                self.view(proposal.parent/'proposal.md')
                apply_choice=self.menu('Apply this proposal?',[(True,'Apply the proposed changes'),(False,'Leave the project unchanged')])
                if apply_choice:
                    from .coordinator_chat import apply as apply_proposal
                    self.show(f'Applied {apply_proposal(self.root,proposal)} file(s). New runs use the updated settings.')
                else: self.show('Proposal left unapplied.')
        elif section=='Globals':
            which=self.menu('Global settings',[
                ('bans','Edit banned words and phrases'),
                ('instructions','Edit generation instructions'),
            ])
            self.edit(self.root/('instructions.md' if which=='instructions' else 'banned.txt')); self.show('Globals saved.')
        elif section=='Sources':
            kind=self.menu('Import a source',[
                ('local','Import a local JSONL file'),
                ('huggingface','Download a Hugging Face dataset'),
            ])
            if kind=='huggingface':
                name=self.prompt('Dataset ID'); split=self.prompt('Split','train'); self.show(core.import_hf(self.root,name,split))
            else: self.show(core.import_source(self.root,self.prompt('JSONL path')))
        elif section=='Generation':
            action=self.menu('Generation',[
                ('prepare','Prepare assignments from a source'),
                ('extract','Extract source facts for writer context'),
                ('coordinate','Run the coordinator for a prepared job'),
                ('run','Run or resume generation'),
            ])
            if action=='extract':
                run=self.job('generate'); self.start('Fact extraction',lambda:core.extract(self.root,run),preflight=(run,'coordinator'))
            elif action=='coordinate':
                run=self.job('generate'); self.start('Coordinator',lambda:core.coordinate(self.root,run),preflight=(run,'coordinator'))
            elif action=='run':
                run=self.job('generate'); self.confirm_provider(run,'generation'); self.start('Generation',lambda:core.execute(self.root,run),preflight=(run,'generation'))
            else: self.show('Prepared: '+str(core.prepare(self.root,self.data_file(),int(self.prompt('Examples per source','1')))))
        elif section=='Validation':
            action=self.menu('Validation',[
                ('report','View a validation report'),
                ('local','Run local validators'),
                ('new_review','Prepare and start an agent review'),
                ('agent','Resume a prepared agent review'),
                ('prepare_repair','Prepare and start repairs'),
                ('run_repair','Start or resume an existing repair'),
            ])
            if action=='report':
                from .reporting import validation_report
                run=self.job('validate'); report=validation_report(run); self.view(report); self.show('Validation report: '+str(report))
            elif action=='agent':
                run=self.job('reviewable'); self.confirm_provider(run,'validation'); self.start('Agent review (run/resume)',lambda:core.review(self.root,run),preflight=(run,'validation'))
            elif action=='new_review':
                source=self.data_file(); run=core.prepare_review(self.root,source)
                count=sum(1 for _ in core.rows(Path(run)/'candidates.jsonl'))
                launch=self.menu('Agent review prepared',[
                    (True,f'Start review now · {count:,} records; progress is checkpointed'),
                    (False,'Leave paused; resume it later from Validation'),
                ],default=0)
                if launch: self.confirm_provider(run,'validation'); self.start('Agent review',lambda:core.review(self.root,run),preflight=(run,'validation'))
                else: self.show(f'Agent review prepared but not started: {run} · {count:,} records')
            elif action=='prepare_repair':
                from .repair import finding_counts, prepare
                source=self.data_file(); validation=self.job('validate'); counts=finding_counts(validation)
                include_review=self.menu('Which unpassed records should be repaired?',[
                    (True,f'All unpassed: {counts.get("fail",0)+counts.get("review",0):,} (failed + review-needed)'),
                    (False,f'Failed only: {counts.get("fail",0):,}'),
                ],default=0)
                run=prepare(self.root,source,validation,include_review)
                targets=sum(1 for _ in core.rows(Path(run)/'assignments.jsonl'))
                launch=self.menu('Repair run prepared',[
                    (True,f'Run now · {targets:,} examples; completed work is saved for resume'),
                    (False,'Leave paused; start it later from Validation'),
                ],default=0)
                if launch:
                    from .repair import execute
                    self.confirm_provider(run,'generation'); self.start('Repair',lambda:execute(self.root,run),preflight=(run,'generation'))
                else: self.show(f'Repair prepared but not started: {run} · {targets:,} examples. Later choose Validation → Start or resume an existing repair.')
            elif action=='run_repair':
                from .repair import execute
                run=self.job('repair'); self.confirm_provider(run,'generation'); self.start('Repair (run/resume)',lambda:execute(self.root,run),preflight=(run,'generation'))
            else:
                source=self.data_file(); stage=self.validation_stage()
                label='Local validation' if stage is None else f'Validation · {stage}'
                self.start(label,lambda:core.validate(self.root,source,stage))
        elif section=='Finished data':
            from .finished import assemble, list_sets, register
            action=self.menu('Finished data',[
                ('add','Add a finished item'),
                ('list','List finished items and status'),
                ('preview','Preview a finished item'),
                ('assemble','Assemble selected items into JSONL'),
            ])
            if action=='add':
                source=Path(self.data_file(include_finished=False))
                name=self.prompt('Finished filename',source.name)
                checked=self.menu('How was this item validated?',[
                    (False,'Use external review or mark finished by hand'),
                    (True,'Attach a passing Wordfactory validation run'),
                ],default=0)
                validation=self.job('validate') if checked else None
                note=self.prompt('Finish note','User marked finished')
                self.show(register(self.root,source,name,validation,note))
            elif action=='list':
                items=list_sets(self.root)
                self.show('\n'.join(f"{item['name']}  {item.get('records', '?')} records  [{item.get('status', 'unknown')}]" for item in items) if items else 'Finished pool is empty.')
            elif action=='preview':
                paths=sorted((self.root/'finished').glob('*.jsonl'))
                item=self.choose('Select finished item',paths); self.view(item)
            elif action=='assemble':
                paths=sorted((self.root/'finished').glob('*.jsonl'))
                items=self.choose_many('Select finished items to assemble',paths)
                output=self.prompt('Output JSONL filename','assembled-dataset.jsonl')
                self.show('Assembled: '+str(assemble(self.root,output,items)))
        elif section=='Contractions':
            from .contractions import propose
            self.show('Proposals: '+str(propose(self.root,self.data_file())))
        elif section=='Frequency': self.show('Results: '+str(core.frequencies(self.root,self.data_file(),int(self.prompt('N-gram size 1-5','1')))))
        elif section=='Dataset stats':
            from .dataset_stats import run as dataset_stats
            action=self.menu('Dataset statistics',[
                ('all','Analyze every export'),
                ('one','Choose one export JSONL'),
            ])
            if action=='all': source=None
            else:
                paths=sorted((self.root/'exports').glob('*.jsonl'))
                if not paths: raise ValueError('No exports found; assemble a dataset first')
                source=self.choose('Select export',paths)
            report=dataset_stats(self.root,source)
            self.show(f'Statistics saved: {report}')
            self.view(report/'stats.md')
        elif section=='Tokenization': self.tokenization()
        elif section=='Sample & diff':
            from .sampling import sample
            source=self.data_file(); count=int(self.prompt('Number of examples','10'))
            mode=self.menu('Compare examples',[
                ('auto','Compare with the most relevant earlier version'),
                ('select','Choose a comparison file'),
                ('none','Show examples without a diff'),
            ])
            comparison=self.data_file() if mode=='select' else None if mode=='none' else 'auto'
            report=sample(self.root,source,count,comparison); self.view(report); self.show('Sample saved: '+str(report))
        elif section=='Viewer': self.view(self.prompt('Text, Markdown, JSON or JSONL path'))
        elif section=='Export':
            source=self.data_file(); validation=self.job('validate'); self.show('Exported: '+str(core.export(self.root,source,validation)))
        elif section=='Dataset card':
            action=self.menu('Dataset card',[
                ('create','Create a card for an exported dataset'),
                ('view','Open an existing card'),
            ])
            if action=='view': self.view(self.prompt('Dataset card path'))
            else:
                from .card import generate
                source=self.choose('Select exported JSONL',sorted((self.root/'exports').glob('*.jsonl'),reverse=True)); self.show('Card created: '+str(generate(self.root,source)))
        elif section=='Runs':
            run=Path(self.job())
            action=self.menu('Run actions',[
                ('status','View run status'),
                ('events','View event log'),
                ('tools','View Domicile tool-call logs'),
                ('provider','Change one role provider'),
                ('profile','Switch provider profile'),
                ('edit','Edit run configuration'),
            ])
            if action=='edit':
                with core.run_lock(run):
                    before=(run/'config.json').read_bytes(); self.edit(run/'config.json'); after=(run/'config.json').read_bytes()
                    if before!=after:
                        import hashlib
                        core.event(run,'configuration_changed',before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=hashlib.sha256(after).hexdigest())
                self.show('Run configuration saved. Resume its stage when ready.')
            elif action=='tools':
                logs=sorted([*run.rglob('tool_calls.jsonl'),*(run/'tool-logs').glob('*.jsonl')],reverse=True)
                if not logs: self.show('This run has no recorded Domicile tool calls yet.')
                else: self.view(self.choose('Select tool-call log',logs))
            elif action=='profile':
                profile=self.choose('Select profile',sorted(core.read_json(self.root/'config.json').get('profiles',{}))); self.show(core.select_profile(self.root,profile,run))
                role=self.menu('Resume a stage?',[
                    (None,'Leave the run paused'),
                    ('coordinator','Resume coordinator'),
                    ('generation','Resume generation'),
                    ('validation','Resume agent validation'),
                ])
                if role:
                    stage={'coordinator':core.coordinate,'generation':core.execute,'validation':core.review}[role]
                    if role=='generation' and (run/'job.json').exists() and core.read_json(run/'job.json').get('kind')=='repair':
                        from .repair import execute as repair_execute
                        stage=repair_execute
                    self.start(role.title(),lambda:stage(self.root,run),preflight=(run,role))
            elif action=='provider':
                role=self.menu('Choose a role',[
                    ('coordinator','Coordinator'),
                    ('generation','Generation'),
                    ('validation','Validation'),
                ],default=1)
                options=core.provider_options(self.root)
                selection=self.choose('Select configured provider',sorted(options)); self.show(core.switch_provider(self.root,run,role,selection))
                resume=self.menu('Resume with this provider?',[(False,'Leave the run paused'),(True,'Resume now')])
                if resume:
                    stage={'coordinator':core.coordinate,'generation':core.execute,'validation':core.review}[role]
                    if role=='generation' and (run/'job.json').exists() and core.read_json(run/'job.json').get('kind')=='repair':
                        from .repair import execute as repair_execute
                        stage=repair_execute
                    self.start(role.title(),lambda:stage(self.root,run),preflight=(run,role))
            elif action=='events': self.view(run/'events.jsonl')
            else: self.show(json.dumps(core.run_status(run),indent=2))
        return True
    def token_settings(self):
        path=self.root/'config.json'; block=(core.read_json(path).get('tokenization') or {}) if path.is_file() else {}
        return block.get('tokenizer'),block.get('max_len')
    def tools_prompt(self,label='Tools JSON for tool schemas (blank = none)'):
        value=self.prompt(label,'').strip()
        if not value: return None
        path=Path(value) if Path(value).is_absolute() else self.root/value
        if not path.is_file(): raise ValueError(f'Tools JSON not found: {path}')
        return value
    def tokenization(self):
        from . import tokenization as tk
        name,max_len=self.token_settings()
        action=self.menu(f'Tokenization · tokenizer {name or "not set"} · max_len {max_len or tk.DEFAULTS["max_len"]}',[
            ('count','Count tokens in a JSONL (totals, supervised, over-length, per generator)'),
            ('mix','Mix finished items by token budget'),
            ('tokenize','Tokenize an export for the trainer (final step)'),
            ('settings','Set the active tokenizer and max_len'),
            ('import','Import a tokenizer (Hugging Face repo id or local folder)'),
            ('list','List imported tokenizers'),
        ])
        if action=='list':
            names=tk.list_tokenizers(self.root); self.show('Imported tokenizers: '+(', '.join(names) if names else 'none. Import one first.'))
        elif action=='import':
            source=self.prompt('HF repo id or local tokenizer folder')
            if not source: raise MenuCancelled()
            label=self.prompt('Name in this project (blank = derived from source)','') or None
            revision=self.prompt('Revision (blank = default branch)','') or None
            self.start('Tokenizer import',lambda:tk.import_tokenizer(self.root,source,label,revision))
        elif action=='settings':
            names=tk.list_tokenizers(self.root)
            if not names: raise ValueError('No tokenizers imported yet. Import one first.')
            chosen=self.menu('Active tokenizer',[(n,n+('  (current)' if n==name else '')) for n in names],default=names.index(name) if name in names else 0)
            raw=self.prompt('max_len (tokens per record)',str(max_len or tk.DEFAULTS['max_len']))
            if not raw.isdigit() or int(raw)<=0: raise ValueError('max_len must be a positive integer')
            path=self.root/'config.json'
            with core.run_lock(self.root):
                settings=core.read_json(path) if path.is_file() else {}
                block=settings.setdefault('tokenization',{}); block['tokenizer']=chosen; block['max_len']=int(raw)
                core.dump(path,settings)
            self.show(f'Tokenization settings saved: tokenizer {chosen}, max_len {int(raw):,}.')
        elif action=='count':
            source=self.data_file(); tools=self.tools_prompt()
            self.start('Token count',lambda:tk.count(self.root,source,tools_json=tools))
        elif action=='tokenize':
            exports=sorted((self.root/'exports').glob('*.jsonl'),reverse=True)
            source=self.choose('Select export JSONL to tokenize',exports)
            output=self.prompt('Output name (written to exports/NAME.tok/)',Path(source).stem)
            holdout=self.prompt(f'Validation holdout examples (blank = {tk.DEFAULTS["holdout"]})','')
            if holdout and not holdout.isdigit(): raise ValueError('holdout must be a whole number')
            tools=self.tools_prompt()
            self.start('Tokenize',lambda:tk.tokenize(self.root,source,output,holdout=int(holdout) if holdout else None,tools_json=tools))
        elif action=='mix': self.mix_menu()
    def mix_menu(self):
        from .mix import mix
        meta=self.root/'finished'/'metadata'
        how=self.menu('Mix by token budget',[
            ('new','Build a new mix spec from finished items'),
            ('existing','Run a saved mix spec'),
        ])
        if how=='existing':
            spec=self.choose('Select mix spec',sorted(meta.glob('mix-*.json'),reverse=True))
            self.start('Mix',lambda:mix(self.root,spec)); return
        items=self.choose_many('Select finished items to mix',sorted((self.root/'finished').glob('*.jsonl')))
        output=self.prompt('Output name (exports/NAME.jsonl)','mix-'+time.strftime('%Y%m%d-%H%M'))
        unit=self.menu('Budget counts which tokens?',[
            ('supervised','Supervised tokens (what the loss sees)'),
            ('tokens','All tokens, prompt included'),
        ])
        components=[]
        for item in items:
            item=Path(item)
            raw=self.prompt(f'{item.name}: share 0-1, token amount like 2000000t, or all','all').strip().lower()
            comp={'item':item.name}
            if raw=='all': comp['all']=True
            elif raw.endswith('t') and raw[:-1].replace(',','').isdigit(): comp['tokens']=int(raw[:-1].replace(',',''))
            else:
                try: comp['share']=float(raw)
                except ValueError: raise ValueError(f'{item.name}: enter a share, an amount ending in t, or all')
            tools=self.tools_prompt(f'{item.name}: tools JSON (blank = none)')
            if tools: comp['tools_json']=tools
            components.append(comp)
        spec={'output':output,'unit':unit,'seed':7,'components':components}
        if any('share' in c for c in components):
            budget=self.prompt(f'Total budget in {unit} tokens').replace(',','')
            if not budget.isdigit() or int(budget)<=0: raise ValueError('Budget must be a positive whole number')
            spec['budget']=int(budget)
        meta.mkdir(parents=True,exist_ok=True)
        spec_path=meta/f'mix-{output}.json'
        if spec_path.exists(): raise ValueError(f'{spec_path} already exists; pick another output name or run it as a saved spec')
        core.dump(spec_path,spec)
        self.start('Mix',lambda:mix(self.root,spec_path))
    def overview(self):
        now=time.monotonic()
        if self._overview_cache and now-self._overview_time<2:
            return self._overview_cache
        try: project=core.read_json(self.root/'project.json')
        except (OSError,json.JSONDecodeError): project={}
        sources=len(list((self.root/'sources').glob('*.jsonl')))
        finished_paths=list((self.root/'finished').glob('*.jsonl'))
        finished_records=0
        for path in finished_paths:
            metadata=path.with_suffix('.finished.json')
            try: finished_records+=int(core.read_json(metadata).get('records',0))
            except (OSError,json.JSONDecodeError,ValueError): pass
        exports=len(list((self.root/'exports').glob('*.jsonl')))
        runs=[path for path in (self.root/'runs').iterdir() if path.is_dir()]
        latest='No runs yet'; run_calls=''
        def short(providers):
            return '   '.join(f"{abbr} {core.provider_label(providers.get(role))}" for role,abbr in (('generation','gen'),('validation','val')))
        try:
            settings=core.read_json(self.root/'config.json') if (self.root/'config.json').is_file() else {}
            roles={role:(entry.get('provider',entry) if isinstance(entry,dict) else {}) for role,entry in settings.get('roles',{}).items()}
            project_calls=short(roles)
            tok=settings.get('tokenization') or {}
            tokenizer=f"{tok.get('tokenizer') or 'not set'} · max_len {tok.get('max_len') or 'default'}"
        except (OSError,json.JSONDecodeError,AttributeError): project_calls='config.json unreadable'; tokenizer='?'
        if runs:
            recent=max(runs,key=lambda path:path.stat().st_mtime)
            try: run_calls=short(core.run_providers(recent))
            except (OSError,json.JSONDecodeError,AttributeError): run_calls='config unreadable'
            events=recent/'events.jsonl'
            if events.is_file() and events.stat().st_size:
                try:
                    with events.open('rb') as f:
                        f.seek(max(0,events.stat().st_size-4096))
                        lines=f.read().splitlines()
                    entry=next((json.loads(line.decode('utf-8')) for line in reversed(lines) if line.strip()),{})
                    latest=f"{recent.name} · {entry.get('event','run')}"
                    if entry.get('role'): latest+=f" · {entry['role']}"
                except (OSError,UnicodeDecodeError,json.JSONDecodeError): latest=recent.name
        self._overview_cache={
            'name':project.get('name','Wordfactory project'),
            'type':project.get('type','unknown').upper(),
            'sources':sources,
            'finished':len(finished_paths),
            'finished_records':finished_records,
            'exports':exports,
            'runs':len(runs),
            'latest':latest,
            'project_calls':project_calls,
            'run_calls':run_calls,
            'tokenizer':tokenizer,
        }
        self._overview_time=now
        return self._overview_cache
    def draw(self):
        h,w=self.s.getmaxyx(); info=self.overview(); self.s.erase()
        title_attr=curses.color_pair(1)|curses.A_BOLD if self.colors else curses.A_BOLD
        good_attr=curses.color_pair(2)|curses.A_BOLD if self.colors else curses.A_BOLD
        dim=curses.A_DIM
        self.put(0,2,'W O R D F A C T O R Y',w-4,title_attr)
        self.put(1,2,f"{info['name']}  ·  {info['type']}  ·  {self.root}",w-4)
        self.put(2,1,'-'*(w-2),w-2,dim)
        nav_top=3; capacity=max(1,h-5)
        start=max(0,min(self.choice-capacity+1,len(self.sections)-capacity))
        for offset,item in enumerate(self.sections[start:start+capacity]):
            index=start+offset; shortcut=f'{index+1} ' if index<9 else '  '
            marker='› ' if index==self.choice else '  '
            attr=(curses.A_REVERSE|curses.A_BOLD) if index==self.choice else 0
            self.put(nav_top+offset,2,marker+shortcut+item,20,attr)
        for y in range(2,h-1): self.put(y,23,'│',1,dim)
        x=26; width=max(1,w-x-2)
        self.put(3,x,'PROJECT OVERVIEW',width,title_attr)
        status_title='STATUS'+(f'  ·  RUNNING: {self.worker_label}  ·  s = stop' if self.running() else '')
        if core.STOP_REQUESTED.is_set() and self.running(): status_title='STATUS  ·  STOPPING: '+str(self.worker_label)
        if h>=22:
            self.put(4,x,f"Type: {info['type']}   Runs: {info['runs']}",width)
            self.put(5,x,f"Sources: {info['sources']}   Finished sets: {info['finished']}   Exports: {info['exports']}",width)
            self.put(6,x,f"Finished records: {info['finished_records']:,}",width)
            self.put(7,x,'Latest: '+info['latest'],width)
            self.put(8,x,'New runs:   '+info['project_calls'],width)
            self.put(9,x,'Latest run: '+(info['run_calls'] or '—'),width,curses.A_BOLD)
            self.put(10,x,'Tokenizer:  '+info['tokenizer'],width)
            self.put(12,x,'SELECTED SECTION',width,dim)
            self.put(13,x,self.sections[self.choice],width,title_attr)
            self.put(14,x,SECTION_HELP.get(self.sections[self.choice],''),width)
            self.put(16,x,status_title,width,good_attr)
            status_top=17
            status_height=max(1,h-19)
        else:
            self.put(4,x,f"Sources {info['sources']}  ·  Finished {info['finished']} ({info['finished_records']:,})  ·  Exports {info['exports']}",width)
            self.put(5,x,'Latest: '+info['latest'],width)
            self.put(6,x,'Latest run: '+(info['run_calls'] or '—'),width,curses.A_BOLD)
            self.put(8,x,f"Section: {self.sections[self.choice]}",width,title_attr)
            self.put(9,x,SECTION_HELP.get(self.sections[self.choice],''),width)
            self.put(h-3,x,status_title,width,good_attr)
            status_top=h-2; status_height=1
        status_lines=[]
        for line in self.message.splitlines() or ['Ready']:
            status_lines.extend(textwrap.wrap(line,width=width,replace_whitespace=False,drop_whitespace=True) or [''])
        status_attr=curses.color_pair(3) if self.colors and any(word in self.message.lower() for word in ('error','failed','paused','stopped')) else 0
        for offset,line in enumerate(status_lines[:status_height]):
            self.put(status_top+offset,x,line,width,status_attr)
        footer='↑/↓ or Tab: move   Enter: open   1–9: quick open   ?: help   '+('s: STOP stage   ' if self.running() else '')+'q: quit'
        self.put(h-1,1,footer,w-2,dim)
        self.s.refresh()
    def loop(self):
        curses.curs_set(0); self.s.keypad(True); self.s.timeout(250)
        while True:
            if self.worker_result is not None:
                result=self.worker_result; self.worker_result=None
                if result.startswith('Coordinator chat: '):
                    run=Path(result.split(': ',1)[1]); proposal=run/'proposal.json'
                    try: self.show(core.read_json(proposal).get('reply',str(run)))
                    except (OSError,json.JSONDecodeError): self.show(result)
                else: self.show(result)
                self._overview_time=0
            self.s.erase(); h,w=self.s.getmaxyx()
            if h<12 or w<55:
                self.put(0,0,'Terminal must be at least 55 columns by 12 rows. Resize or press q.',w-1)
                self.s.refresh()
                if self.s.getch()==ord('q'): break
                continue
            self.draw(); key=self.s.getch()
            if key==ord('q'):
                if self.running(): self.show('A stage is still running. Press s to stop it, or wait for it to finish.')
                else: break
            elif key==ord('s'):
                try: self.request_stop()
                except MenuCancelled: self.show('Stop cancelled; the stage is still running.')
            elif key==ord('?'):
                self.show('Keyboard help:\nUse arrows or Tab to move through sections. Enter opens a section. Action menus accept arrows, Tab, Enter, or number shortcuts. Esc goes back. Use Space to select multiple finished sets.')
            elif ord('1')<=key<=ord(str(min(9,len(self.sections)))):
                self.choice=key-ord('1')
                try: self.act()
                except MenuCancelled: self.show('Returned to the project dashboard.')
                except Exception as e: self.show(f'{type(e).__name__}: {e}')
                self._overview_time=0
            elif key in (9,curses.KEY_DOWN,ord('j')): self.choice=(self.choice+1)%len(self.sections)
            elif key in (curses.KEY_UP,ord('k'),curses.KEY_BTAB): self.choice=(self.choice-1)%len(self.sections)
            elif key==curses.KEY_HOME: self.choice=0
            elif key==curses.KEY_END: self.choice=len(self.sections)-1
            elif key in (10,13,curses.KEY_ENTER):
                try:
                    if self.act() is False: break
                except MenuCancelled: self.show('Returned to the project dashboard.')
                except Exception as e: self.show(f'{type(e).__name__}: {e}')
                self._overview_time=0
