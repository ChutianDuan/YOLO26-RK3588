"""Optional WebKitGTK 4.1 end-to-end check with an ephemeral local authenticated server.

Run as /usr/bin/python3 -B -m test.tools.browser --output /tmp/visiontrack-ui
on a machine with an active GTK display. Never record a live private camera.
"""
from __future__ import annotations

import argparse
import base64
import json
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import GLib, Gtk, WebKit2 as WebKit

from edgevision import experiment_reports, media
from edgevision.experiments import history
from edgevision.scenarios import RUNS
from edgevision.web import Server
from edgevision.workbench import Workbench


class Browser:
    def __init__(self, output: Path, width: int, height: int) -> None:
        self.window = Gtk.OffscreenWindow()
        self.view = WebKit.WebView.new_with_context(WebKit.WebContext.new_ephemeral())
        self.window.set_default_size(width, height)
        self.window.add(self.view)
        settings = self.view.get_settings()
        settings.set_hardware_acceleration_policy(WebKit.HardwareAccelerationPolicy.NEVER)
        settings.set_enable_write_console_messages_to_stdout(True)
        self.view.get_user_content_manager().add_script(WebKit.UserScript.new(
            """window.testErrors=[];
            addEventListener('error',e=>testErrors.push(e.message||'load failed'),true);
            addEventListener('unhandledrejection',e=>testErrors.push(String(e.reason)));
            window.el=s=>document.querySelector(s);
            window.click=s=>el(s).click();
            window.change=(s,v)=>{let n=el(s);n.value=v;
              n.dispatchEvent(new Event('input',{bubbles:true})); n.dispatchEvent(new Event('change',{bubbles:true}));};""",
            WebKit.UserContentInjectedFrames.TOP_FRAME, WebKit.UserScriptInjectionTime.START, None, None))
        self.window.show_all()
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.loaded = False
        self.view.connect("load-changed", self._loaded)
        self.view.connect("load-failed", lambda _, event, uri, error: print("load failed", event, error.code, flush=True))
        self.view.connect("web-process-terminated", lambda *args: print("WebKit process stopped", args[-1], flush=True))

    def _loaded(self, _, event) -> None:
        print("WebKit", event.value_nick, flush=True)
        self.loaded = event == WebKit.LoadEvent.FINISHED

    def close(self) -> None:
        self.window.destroy()

    def _async(self, run: Callable, finish: Callable, seconds: float = 12.0):
        loop = GLib.MainLoop()
        result, errors = [], []

        def done(_, data, *args) -> None:
            try:
                result.append(finish(data))
            except GLib.Error as error:
                errors.append(error)
            finally:
                loop.quit()

        timer = GLib.timeout_add(round(1000*seconds), loop.quit)
        run(done)
        loop.run()
        if not result and not errors:
            raise TimeoutError("WebKit event timeout")
        GLib.source_remove(timer)
        if errors:
            raise errors[0]
        return result[0]

    def js(self, expression: str):
        script = "JSON.stringify((" + expression + ") ?? null)"
        result = self._async(lambda done: self.view.evaluate_javascript(script, -1, None, None, None, done),
                             self.view.evaluate_javascript_finish)
        return json.loads(result.to_string())

    @staticmethod
    def settle(ms: int = 150) -> None:
        loop = GLib.MainLoop()
        GLib.timeout_add(ms, loop.quit)
        loop.run()

    def wait(self, expr: str, seconds: float = 14) -> None:
        limit = time.monotonic()+seconds
        while time.monotonic() < limit:
            self.settle(75)
            if self.js("!!(" + expr + ")"):
                return
        state = self.js("[document.title,document.body.innerText.slice(0,1000),window.testErrors]")
        raise AssertionError(f"timeout: {expr} -- {state}")

    def shot(self, name: str) -> None:
        self.settle(320)
        if self.js("el('#origin')?.textContent.includes('USB 实摄')"):
            raise AssertionError("refuse to retain live camera images")
        surface = self._async(lambda done: self.view.get_snapshot(
            WebKit.SnapshotRegion.VISIBLE, WebKit.SnapshotOptions.NONE, None, done), self.view.get_snapshot_finish)
        surface.write_to_png(str(self.output / (name + ".png")))
        state = self.js("""({viewport:[innerWidth,innerHeight],size:[document.documentElement.scrollWidth,
            document.documentElement.scrollHeight],title:document.title,errors:window.testErrors})""")
        print(name, state, flush=True)
        assert not state["errors"], state
        assert state["size"][0] <= state["viewport"][0] + 1, "horizontal overflow"


def check_identity_rows(b: Browser) -> None:
    """A shared global ID links both rows without conflating the local observations."""
    b.wait("!el('#list').hidden && document.querySelectorAll('#boxRows tr.selected').length===2")
    assert b.js("""(()=>{const [a,z]=document.querySelectorAll('#boxRows tr.selected');
        return a.nextElementSibling===z && a.dataset.camera==='0' && z.dataset.camera==='1' &&
          a.dataset.identity.startsWith('G') && a.dataset.identity===z.dataset.identity &&
          a.querySelector('.lid') && z.querySelector('.lid') &&
          a.querySelector('.swatch').style.cssText===z.querySelector('.swatch').style.cssText;})()""")
    b.js("""(()=>{const row=el('#boxRows tr.selected');
        row.focus();
        row.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowDown',bubbles:true}));
        // The table can be redrawn between moving focus and pressing Enter.
        change('#threshold',el('#threshold').value);
        document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
        })()""")
    b.wait("""el('#boxRows tr[aria-current=true]')?.innerText.includes('B G') &&
        document.activeElement.matches('#boxRows tr[aria-current=true]') &&
        el('#details').innerText.includes('相机 B') && el('#path')""")
    b.js("click('#boxRows tr.selected')")
    b.wait("el('#boxRows tr[aria-current=true]')?.innerText.includes('A G') && el('#path')")
    print("adjacent global ID rows, local observation and keyboard focus verified", flush=True)


def inspect_identity_checks(b: Browser, run_id: str) -> None:
    b.js("location.hash='work/'+ " + json.dumps(run_id))
    b.wait("el('#stage')?.dataset.run===" + json.dumps(run_id) +
           " && el('#origin')?.innerText.includes('同源双路回放') && el('.hint-image')?.hidden", 40)
    b.js("click('[data-tab=events]')")
    b.wait("el('#eventFilter option[value=checks]')", 30)
    b.js("change('#eventFilter','checks')")
    b.wait("el('#caseGroup option[value=crossing-same]') && el('[data-link]')", 30)
    b.js("change('#threshold',0),change('#caseGroup','clear-same')")
    b.wait("el('#caseGroup option:checked')?.value==='clear-same' && el('.link-check b')?.innerText.includes('可见')")
    b.js("change('#outcome','correct')")
    b.wait("el('#outcome option:checked')?.value==='correct' && el('.link-check .tag')?.textContent==='判断正确'")
    b.js("click('[data-link]:not([disabled])')")
    b.wait("el('[data-link].selected') && el('#boxRows tr.selected')", 25)
    b.wait("document.querySelectorAll('#boxRows tr.selected').length===2")
    b.shot('identity-checks')
    b.js("click('[data-tab=list]')")
    check_identity_rows(b)
    # The next point belongs to the other camera in this annotated pair. A
    # successful frame seek alone would leave A focused instead of B.
    pair = b.js("el('#position').dataset.pair")
    b.js("click('#path')")
    b.wait("el('#dialog[open] #cursor')?.textContent.includes('相机 A')")
    b.js("change('#scrub',+el('#scrub').value+1)")
    b.wait("el('#cursor').textContent.includes('相机 B') && el('#cursor').dataset.pair===" + json.dumps(pair))
    b.js("click('#jumpObs')")
    b.wait("el('#position').dataset.pair===" + json.dumps(pair) +
           " && el('#boxRows [aria-current=true]')?.dataset.camera==='1' && el('#details').innerText.includes('相机 B')")
    # A shared GID stays selected in solo mode. Details must follow the visible observation.
    b.js("click('#layout')")
    b.wait("el('#boxRows tr.selected')?.textContent.startsWith('A G') && el('#details').textContent.includes('相机 A')")
    gid = b.js("el('#boxRows tr.selected').dataset.identity")
    b.js("click('#layout')")
    b.wait("el('#boxRows tr.selected')?.textContent.startsWith('B G') && el('#details').textContent.includes('相机 B')")
    assert b.js("el('#boxRows tr.selected').dataset.identity") == gid
    b.js("click('#layout')")
    b.js("(()=>{window.oldCases=el('#caseGroup');click('[data-tab=events]');})()")
    b.wait("el('#caseGroup')!==oldCases && el('#caseGroup')?.value==='clear-same' && el('#outcome').value==='correct'")
    b.js("change('#caseGroup','crossing-same')")
    b.wait("el('.link-check b')?.innerText.includes('交汇候选') || el('.checks .empty')")
    b.js("change('#outcome','missing')")
    b.wait("el('.link-check .tag')?.textContent==='观测缺失'")
    b.js("change('#caseGroup','')")
    b.wait("el('#newer') && el('#caseGroup option:checked')?.value===''")
    b.js("click('#newer')")
    b.wait("el('#older')")
    b.js("change('#outcome','wrong')")
    b.wait("!el('#older') && (el('.link-check .tag')?.textContent==='身份判错' || el('.checks .empty'))")
    if b.js("!!el('[data-link]:not([disabled])')"):
        b.js("click('[data-link]:not([disabled])')")
        b.wait("el('[data-link].selected') && el('#boxRows tr.selected')")
        b.shot('misassociation')
    b.js("change('#eventFilter','cross')")
    b.wait("!el('#outcome') && el('#eventFilter')")


def inspect_handoff(b: Browser, run_id: str) -> None:
    b.js("location.hash='work/'+ " + json.dumps(run_id))
    b.wait("el('#origin')?.innerText.includes('受控交接夹具') && el('#path')")
    b.js("click('#overlays'),click('[data-flag=image]'),click('#closeDlg')")
    b.wait("sessionStorage.getItem('hidePixels')==='1' && el('.hint-image').hidden")
    b.js("""(()=>{const request=fetch;window.hiddenReads=0;window.fetch=(u,o)=>{
      if(new URL(u,location.href).pathname==='/api/picture')window.hiddenReads++;
      return request(u,o);};window.restorePictureRequests=()=>window.fetch=request;})()""")
    b.js("click('[data-tab=events]')")
    b.wait("el('#gidFilter')")
    b.js("click('#gidFilter')")
    b.wait("el('#gidFilter[checked]')")
    b.js("change('#eventFilter','cross')")
    b.wait("el('.event')?.textContent.includes('交接候选') && document.querySelectorAll('.event').length===1")
    b.js("click('#layout')")
    b.wait("el('[data-cam=\"1\"]').hidden")
    b.js("click('[data-event]')")
    b.wait("el('[data-cam=\"0\"]').hidden && !el('[data-cam=\"1\"]').hidden")
    b.js("click('#layout')")
    b.wait("el('#evidence')?.textContent.includes('跨镜历史匹配') && el('#path')")
    b.wait("document.querySelectorAll('#viewPair canvas').length===2 && el('#viewPair canvas').getContext('2d').getImageData(130,87,1,1).data[3]>0")
    b.shot("handoff")
    b.js("click('#viewPair button:first-child')")
    b.wait("el('#boxRows tr.selected')?.textContent.includes('A G')")
    b.js("click('#viewPair button:last-child')")
    b.js("click('[data-tab=list]')")
    b.wait("el('#boxRows tr.selected')?.textContent.includes('B G')")
    b.js("click('#path')")
    b.wait("document.querySelectorAll('#dialog[open] .pathmap').length===2")
    b.shot("cross-path")
    b.js("change('#scrub',0)")
    b.wait("el('#cursor')?.textContent.includes('相机 A')")
    b.js("click('#jumpObs')")
    b.wait("el('#boxRows tr.selected')?.textContent.includes('A G')")
    assert b.js("hiddenReads===0"), "metadata-only view fetched a picture"
    b.js("restorePictureRequests(),click('#overlays'),click('[data-flag=image]'),click('#closeDlg')")
    b.wait("sessionStorage.getItem('hidePixels')==='0' && el('.hint-image').hidden")
    b.js("click('[data-tab=events]')")
    b.wait("el('.event')?.textContent.includes('交接候选')")
    b.js("click('[data-event]')")
    b.wait("el('#viewPair canvas')?.getContext('2d').getImageData(130,87,1,1).data[3]>0")
    print("no picture downloads with images disabled and cross-camera thumbnails restored", flush=True)


def select_file(b: Browser, clip: Path, drop: bool = False) -> None:
    if not 1 <= clip.stat().st_size <= (1 << 20):
        raise ValueError("choose a small public video of up to 1 MiB")
    encoded = base64.b64encode(clip.read_bytes()).decode("ascii")
    select = ("el('#dropzone').ondrop({preventDefault(){},dataTransfer:t});" if drop else
              "el('#file').files=t.files;el('#file').dispatchEvent(new Event('change'));")
    b.js("(()=>{let t=new DataTransfer();t.items.add(new File([Uint8Array.from(atob("+
         json.dumps(encoded)+"),c=>c.charCodeAt(0))],"+json.dumps(clip.name)+"));"+select+"})()")
    b.wait("el('#dialog[open] #file')?.files[0]?.name===" + json.dumps(clip.name))


def import_clip(b: Browser, clip: Path, still: bool = False) -> None:
    select_file(b, clip)
    if still:
        b.wait("el('#videoOptions').hidden")
    else:
        b.js("click('#avi')")
    b.js("click('#doImport')")
    b.wait("el('#upload .error')?.textContent.includes('已导入')", 60)
    b.js("click('#clips [data-clip]')")
    if still:
        b.wait("el('#scenario')?.value==='image' && el('[data-input]')?.value")
        return
    b.wait("el('#scenario')?.value==='dual-replay' && +el('#p-benchmark_seconds').value===0")
    assert b.js("Array.from(document.querySelectorAll('[data-input]')).filter(x=>x.value).length===2")
    b.js("change('#scenario','multi-video')")
    b.wait("Array.from(document.querySelectorAll('[data-input]')).filter(x=>x.value).length===4")
    b.wait("el('#p-decoder')?.value==='opencv' && el('#p-decoder').disabled && !el('#p-decode_threads').disabled")
    b.js("change('#p-decode_threads',2)")
    assert b.js("el('#p-decode_threads').validity.valid && !el('#run').disabled")
    b.js("change('#scenario','video')")
    b.wait("el('[data-input]')?.value")


def launch(b: Browser, kind: str, seconds: int) -> None:
    b.js("location.hash='work'")
    b.wait("el('#new')")
    b.js("click('#new')")
    b.wait("el('#dialog[open] #run')")
    b.js("change('#scenario'," + json.dumps(kind) + ")")
    b.js("change('#p-benchmark_seconds'," + str(seconds) + ")")
    b.js("click('#run')")
    b.wait("el('#stop') && el('#position')?.innerText && el('.hint-image')?.hidden")


def check_late_identity(b: Browser, run_id: str) -> None:
    """Withhold the first assigned ID until the actual B observation is visible."""
    b.js("""(key=>{const real=fetch;let first=true;window.fetch=async(u,o)=>{
        const url=new URL(u,location.href),params=url.searchParams,res=await real(u,o);
        if(!res.ok||params.get('id')!==key)return res;
        if(first&&url.pathname==='/api/page'){
            const data=await res.json(),box=data.frames[0].channels[0].boxes.find(x=>x.gid!=null);
            window.originalId=box.gid;
            box.gid=null;first=false;
            return new Response(JSON.stringify(data));
        }
        if(url.pathname==='/api/track'&&params.has('pair')&&params.has('det')){
            window.fetch=real;
            await new Promise(resolve=>window.releaseTrack=resolve);
        }
        return res;
    };location.hash='work/'+key;})(""" + json.dumps(run_id) + ")")
    b.wait("window.releaseTrack && el('#boxRows tr.selected')?.textContent.includes('A L')")
    b.js("change('#seek',95)")
    b.wait("el('#boxRows tr')?.textContent.includes('B G'+originalId) && !el('#boxRows tr.selected')")
    b.js("window.releaseTrack()")
    b.wait("el('#boxRows tr.selected')?.textContent.includes('B G'+originalId) && el('#path')")
    b.js("location.hash='lab'")
    b.wait("el('#results [data-run]')")
    print("late assignment followed across cameras", flush=True)


def check_missing_picture(b: Browser) -> None:
    """Reject one HTTP response, never replace the media or model output."""
    b.js("""(()=>{const real=fetch;window.fetch=(u,o)=>{
        const url=new URL(u,location.href);
        if(url.pathname==='/api/picture'&&url.searchParams.get('camera')==='0'){
            window.fetch=real;
            return Promise.resolve(new Response(JSON.stringify({error:'摘要不符'}),{status:422}));
        }
        return real(u,o);
    };})()""")
    b.js("click('#next')")
    b.wait("""!el('[data-cam="0"] .hint-image').hidden &&
        el('[data-cam="0"] .hint-image').textContent.includes('摘要不符') &&
        el('[data-cam="1"] .hint-image').hidden""")
    assert b.js("""el('[data-cam="0"] canvas').getContext('2d').getImageData(5,5,1,1).data[3]===0""")
    b.js("click('#previous')")
    b.wait("el('#position').innerText.startsWith('帧 1 ') && el('.hint-image').hidden")
    print("channel-specific integrity failure and recovery passed", flush=True)


def check_playback_failure(b: Browser) -> None:
    """A page timeout must pause playback. An invalid page must clear stale content."""
    if not b.js("+el('#seek').max>72"):
        raise AssertionError("recovery requires at least 74 pairs")
    b.js("change('#seek',71)")
    b.wait("el('#position')?.innerText.startsWith('帧 72 ')")
    b.js("""(()=>{const real=fetch;let attempts=0;
        window.fetch=(u,o)=>{
            if(new URL(u,location.href).pathname!=='/api/page')return real(u,o);
            if(!attempts++)return Promise.reject(new TypeError('网络中断'));
            window.fetch=real;
            return Promise.resolve(new Response(JSON.stringify({error:'记录摘要不符'}),{status:400}));
        };
        click('#play');
    })()""")
    b.wait("el('#play')?.title==='播放' && el('#notice').innerText.includes('网络中断')")
    b.js("click('#next')")
    b.wait("el('#reopen') && !el('.view canvas') && el('#stage').innerText.includes('记录摘要不符')")
    b.js("click('#reopen')")
    b.wait("el('#position')?.innerText.startsWith('帧 1 ') && el('.hint-image')?.hidden")
    print("playback paused on failure, invalid page cleared and reopened", flush=True)


def check_reconnect(b: Browser) -> None:
    """Drop a page fetch and suppress status responses until the real run finishes."""
    b.js("""(()=>{const real=fetch;window.pageAttempts=0;window.holdStatus=false;window.lostEnd=false;
        window.fetch=async(u,o)=>{
            const p=new URL(u,location.href).pathname;
            if(p==='/api/page'&&++pageAttempts===1)throw new TypeError('lost page');
            const res=await real(u,o);
            if(p==='/api/status'&&holdStatus){
                const r=await res.json();
                if(!r.active&&r.job?.status==='completed')lostEnd=true;
                throw new TypeError('lost status');
            }
            return res;
        };window.restore=()=>{window.fetch=real;};})()""")
    b.wait("pageAttempts>=2 && el('#origin').textContent.includes('回放')")
    b.js("window.holdStatus=true")
    b.wait("el('#service.offline')")
    b.wait("window.lostEnd", 45)
    b.js("window.restore()")
    b.wait("el('#service.ready') && !el('#stop') && el('#new') && el('.source>.tag').textContent==='离线回放'")
    print("live frame and missed terminal status recovery passed", flush=True)


def open_trace_with_delayed_directory(b: Browser) -> None:
    """Keep the real directory response pending while a frame edit is dispatched."""
    b.js("""(()=>{const real=fetch;
        window.earlyTrace=0;
        window.fetch=async(u,o)=>{
            const url=new URL(u,location.href);
            if(url.pathname==='/api/trace')window.earlyTrace++;
            if(url.pathname==='/api/history' && url.searchParams.get('scope')==='trace'){
                await new Promise(resolve=>{window.resumeTrace=()=>{window.fetch=real;resolve();};});
            }
            return real(u,o);
        };
        click('[data-inspect=trace]');
    })()""")
    b.wait("window.resumeTrace && el('#sampleRun').disabled && el('#frameId').disabled")
    b.js("change('#frameId',1)")
    b.settle(300)
    assert b.js("!window.earlyTrace && el('#sampleRun').disabled && el('#frameId').disabled")
    b.js("window.resumeTrace()")
    b.wait("!el('#sampleRun').disabled")
    assert b.js("el('#frameId').disabled===!el('#sampleRun').value")
    print("frame edits cannot preempt the Trace directory or reuse the previous run", flush=True)


def check_trace_position(b: Browser) -> None:
    """Delay one genuine response while the user requests a different frame twice."""
    b.js("""(()=>{
        const real=fetch;
        window.traceRequests=[];
        window.fetch=async(u,o)=>{
            const url=new URL(u,location.href);
            if(url.pathname!=='/api/trace')return real(u,o);
            const order=window.traceRequests.push(url.searchParams.get('frame'));
            const response=await real(u,o);
            if(order===1)await new Promise(resolve=>{window.deliverTrace=resolve;});
            return response;
        };
        window.restoreTraceRequests=()=>{window.fetch=real;};
        change('#frameId',1);
    })()""")
    b.wait("typeof window.deliverTrace==='function'", 50)
    b.js("change('#frameId',3)")
    b.settle(320)
    b.js("change('#frameId',2)")
    b.settle(320)
    assert b.js("window.traceRequests.join(',')==='1' && !el('#frameId').disabled")
    b.js("window.deliverTrace()")
    b.wait("el('#gauge') && el('#telemetry').textContent.includes('源帧 2')", 50)
    assert b.js("window.traceRequests.join(',')==='1,2' && el('#frameId').value==='2'")
    b.js("window.restoreTraceRequests()")
    print("Trace coalesced pending edits and showed the latest selected frame", flush=True)


def inspect_batch_summary(b: Browser) -> None:
    """Exercise both a single four-run schedule and repeated batches spanning multiple pages."""
    def open_batch(name: str, size: int, start: str) -> None:
        b.js(f"click('[data-name={name}]')")
        b.wait("el('#summaryGroup') && !el('#results[aria-busy]') && el('#results input')")
        b.js("click('#summaryGroup')")
        b.wait(f"el('#dialog[open] #rangeMetric') && document.querySelectorAll('.trial-range').length==={size}", 45)
        assert b.js("el('#rangeMetric').value") == start
        assert b.js("!!el('#saveSummary')")

    def leave_batch() -> None:
        b.js("click('#closeDlg'),click('#allRuns')")
        b.wait("!el('#results[aria-busy]') && !el('#allRuns') && !el('#results tr.selected')")

    open_batch("dual-schedule", 4, "detection_fps")
    b.js("change('#rangeMetric','detection_p99_ms')")
    b.wait("el('#rangeHelp').textContent.includes('P99')")
    b.shot("schedule-range")
    b.js("click('#closeDlg'),click('#clear')")
    b.js("Array.from(document.querySelectorAll('#results input')).slice(0,4).forEach(n=>n.click())")
    b.wait("document.querySelectorAll('#results tr.selected').length===4")
    b.js("click('#compare')")
    inspect_comparison(b)
    b.js("click('#allRuns')")
    b.wait("!el('#results[aria-busy]') && !el('#allRuns')")

    for name, start in (("dual-ptq", "detection_fps"), ("ptq", "model_fps")):
        b.js("click('#batches')")
        b.wait("el('#dialog[open] #groups')")
        if not b.js(f"!!el('[data-name={name}]')"):
            b.js("click('#closeDlg')")
            continue
        open_batch(name, 3, start)
        if name == "dual-ptq" and b.js("!!el('#rangeMetric option[value=\"global.idf1\"]')"):
            b.js("change('#rangeMetric','global.idf1')")
            b.wait("el('#rangeMetric').value==='global.idf1'")
        b.shot(name)
        b.js("click('[data-group]')")
        b.wait("el('#dialog[open] .comparison') && el('.bars-compare')", 45)
        leave_batch()


def inspect_comparison(b: Browser) -> None:
    b.wait("el('#dialog[open] .bars-compare') && el('#compareScope option[value=\"p99\"]')")
    b.js("change('#compareMetric',2)")
    b.wait("el('.bars-compare')")
    b.shot("matrix")
    b.js("change('#compareScope','1')")
    b.wait("el('#compareTable tbody tr')")
    b.js("change('#compareScope','p99')")
    b.wait("el('#compareTable')?.innerText.includes('RKNN')")
    b.shot("stages")
    before = b.js("el('#dialog .comparison small').textContent")
    b.js("click('[data-base]')")
    b.wait("el('#dialog .comparison small')?.textContent!==" + json.dumps(before) + " && el('#compareTable tbody tr')")
    b.js("click('#closeDlg')")


def inspect_first_run(b: Browser, args: argparse.Namespace) -> None:
    if args.read_only:
        b.wait("el('#showLab') && !el('#import') && !el('#dropzone')")
        b.shot("empty-readonly")
        b.js("click('#showLab')")
    else:
        b.wait("el('#dropzone') && document.querySelectorAll('[data-preset]').length===5")
        b.shot("first-run")
        has_fixture = b.js("el('[data-preset=dual-replay]').innerText.includes('可配置')")
        assert b.js("!!el('#example') && !el('#records')") == has_fixture
        if has_fixture:
            b.js("click('#example')")
            b.wait("el('#dialog[open] #scenario')?.value==='dual-replay'")
            assert b.js("!el('#run').disabled && el('#p-schedule').value==='shared' && "
                        "el('#p-reid').value==='true' && el('#p-web_fps').value==='8'")
            b.js("click('#closeDlg')")
        for scenario in ("dual-camera", "single-camera", "dual-replay", "single-replay", "image"):
            b.js(f"click('[data-preset={scenario}]')")
            b.wait(f"el('#dialog[open] #scenario')?.value==='{scenario}'")
            assert b.js("el('#run').disabled===!el('#unavailable').hidden")
            b.js("click('#closeDlg')")
        b.js("click('#first')")
        b.wait("el('#dialog[open] #upload')")
        b.js("click('#closeDlg')")
        if args.upload_image:
            select_file(b, args.upload_image, drop=True)
            assert b.js("el('#videoOptions').hidden && !el('#doImport').disabled")
            b.js("click('#closeDlg')")
        if args.upload:
            select_file(b, args.upload, drop=True)
            b.wait("!el('#videoOptions').hidden")
            b.js("click('#doImport')")
            b.wait("el('#upload .error')?.textContent.includes('已导入')", 60)
            b.js("click('#clips [data-clip]')")
            b.wait("el('#scenario')?.value==='dual-replay' && !el('#run').disabled")
            assert b.js("el('#p-benchmark_seconds').value==='0'")
            if args.launch:
                b.js("click('#run')")
                b.wait("el('#position')?.innerText && el('#service.ready') && el('.hint-image')?.hidden", 40)
                b.shot("first-results")
                return
            b.js("click('#closeDlg')")
        b.js("location.hash='lab'")
    b.wait("el('#results .empty')")
    b.shot("empty-lab")
    b.js("location.hash='monitor'")
    b.wait("el('.cpu-grid')")
    b.js("click('[data-inspect=trace]')")
    b.wait("el('#telemetry .empty')")
    b.shot("empty-trace")


def exercise(b: Browser, url: str, args: argparse.Namespace) -> None:
    b.view.load_uri(url)
    limit = time.monotonic()+40
    while not b.loaded and time.monotonic() < limit:
        b.settle(100)
    if not b.loaded:
        raise TimeoutError("WebKit load timeout")
    b.wait("window.el && el('#service.ready') && el('h1')")
    if args.first_run:
        inspect_first_run(b, args)
        return
    if args.run:
        b.js("location.hash='work/'+ " + json.dumps(args.run))
        b.wait("el('#stage')?.dataset.run===" + json.dumps(args.run))
    b.wait("el('#position')?.innerText && el('#boxRows tr[data-index]') && el('.hint-image')?.hidden")
    b.shot("workbench")
    if b.js("document.querySelectorAll('#boxRows tr.selected').length===2"):
        check_identity_rows(b)
    if args.read_only:
        assert b.js("!el('#new')&&!el('#import')")
        b.js("location.hash='lab'")
        b.wait("el('#results [data-run]')")
        assert not b.js("!!el('#create')")
        b.shot("readonly")
        return
    if args.quick:
        return
    if args.recovery:
        check_missing_picture(b)
        check_playback_failure(b)
    b.js("click('#next')")
    b.wait("el('#position').innerText.startsWith('帧 2 ')")
    b.js("click('#previous')")
    b.wait("el('#position').innerText.startsWith('帧 1 ')")
    b.js("click('#play')")
    b.wait("!el('#position').innerText.startsWith('帧 1 ')")
    b.js("click('#play')")
    b.js("change('#seek',Math.floor(+el('#seek').max/2))")
    b.wait("el('#boxRows tr[data-index]')")
    b.js("change('#threshold',1)")
    b.wait("el('#boxCount').textContent==='0'")
    b.js("change('#threshold',0.25)")
    b.wait("el('#boxRows tr[data-index]')")
    b.js("click('#boxRows tr[data-index]')")
    b.wait("el('#path')")
    b.js("click('#path')")
    b.wait("el('#dialog[open] .pathmap')")
    b.shot("trajectory")
    b.js("click('#closeDlg')")
    b.js("click('#overlays')")
    b.js("click('[data-flag=trails]')")
    b.js("click('#closeDlg')")
    if b.js("!!el('#layout')"):
        b.js("click('#layout')")
        b.shot("camera-a")
        b.js("click('#layout')")
        b.wait("el('[data-cam=\"0\"]').hidden")
        b.js("click('#layout')")
    b.js("click('[data-tab=diagnostics]')")
    b.wait("el('#diagnostics h3')")
    b.shot("diagnostics")
    b.js("click('[data-tab=events]')")
    b.wait("el('#eventFilter')")
    b.js("change('#eventFilter','anomaly')")
    b.shot("events")
    b.js("click('#records')")
    b.wait("el('#dialog[open] [data-pick]')")
    if args.run:
        b.js("change('#searchRecord'," + json.dumps(args.run) + ")")
        b.wait("document.querySelectorAll('#dialog [data-pick]:not([hidden])').length===1")
        b.js("change('#recordType','camera')")
        b.wait("!el('#noRecords').hidden")
    b.js("click('#closeDlg')")
    b.js("click('#import')")
    b.wait("el('#dialog[open] #upload')")
    b.shot("import")
    if args.upload:
        import_clip(b, args.upload)
    b.js("click('#closeDlg')")
    if args.upload_image:
        b.js("click('#import')")
        b.wait("el('#dialog[open] #upload')")
        import_clip(b, args.upload_image, True)
        b.js("click('#closeDlg')")
    b.js("click('#new')")
    b.wait("el('#dialog[open] #scenario')")
    b.js("change('#scenario','multi-video')")
    b.wait("el('#p-decoder')?.value==='opencv' && !el('#p-decoder').disabled")
    b.js("change('#p-decode_threads',2),change('#p-decoder','mpp')")
    b.wait("el('#p-decode_threads').disabled && +el('#p-decode_threads').value===1")
    b.js("change('#p-decoder','opencv')")
    b.wait("!el('#p-decode_threads').disabled")
    b.js("change('#scenario','single-replay')")
    b.wait("el('#p-core_masks')")
    b.js("change('#scenario','video')")
    b.js("change('#p-video_flow','false')")
    b.wait("el('#p-video_tracking').value==='true' && el('#p-detect_fps').disabled && el('#p-lk_scale').disabled")
    b.js("change('#p-video_flow','true')")
    b.wait("!el('#p-detect_fps').disabled && !el('#p-video_model_async').disabled")
    b.js("change('#p-video_tracking','false')")
    assert b.js("el('#p-video_flow').disabled")
    b.wait("el('#p-detect_fps').disabled && +el('#p-detect_fps').value===0")
    b.js("change('#scenario','dual-replay')")
    b.wait("+el('#p-osnet_interval_ms')?.value===100 && +el('#p-osnet_queue_depth')?.value===8")
    b.js("change('#p-reid','false')")
    b.wait("el('#p-osnet_interval_ms').disabled && el('#p-osnet_model').disabled && el('#p-osnet_queue_depth').disabled")
    b.js("change('#p-reid','true'),change('#p-osnet_interval_ms',19)")
    b.wait("!el('#p-osnet_interval_ms').disabled && el('#p-osnet_interval_ms').validity.rangeUnderflow")
    b.js("change('#p-osnet_interval_ms',20)")
    assert b.js("el('#p-osnet_interval_ms').validity.valid")
    b.js("change('#p-osnet_queue_depth',9)")
    b.wait("el('#p-osnet_queue_depth').validity.rangeOverflow")
    b.js("change('#p-osnet_queue_depth',4)")
    assert b.js("el('#p-osnet_queue_depth').validity.valid")
    b.shot("scenario")
    b.js("click('#closeDlg')")
    if args.handoff:
        if args.recovery:
            check_late_identity(b, args.handoff)
        inspect_handoff(b, args.handoff)
    if args.checks:
        inspect_identity_checks(b, args.checks)
    if args.video:
        b.js("location.hash='work/'+ " + json.dumps(args.video))
        b.wait("el('#origin')?.innerText.includes('文件回放') && el('.hint-image')?.hidden", 40)
        b.js("change('#seek',Math.min(+el('#seek').max,150))")
        b.wait("el('#boxRows tr[data-index]') && el('.hint-image').hidden")
        b.js("click('#boxRows tr[data-index]')")
        b.wait("el('#path')")
        b.shot("video")
    b.js("location.hash='models'")
    b.wait("el('#spec h3')")
    b.js("click('#verify')")
    b.wait("!el('#verify').disabled", 30)
    b.shot("models")
    b.js("click('#reference')")
    b.wait("el('#dialog[open] #refMetric')?.value==='fps' && document.querySelectorAll('.ref-bar').length===3")
    b.wait("el('#refView').innerText.includes('混合量化') && el('#refPlot').innerText.includes('52.125')")
    b.shot("reference-ptq")
    b.js("change('#refMetric','map50')")
    b.wait("el('#refPlot').innerText.includes('0.4707') && !el('#refPlot b')")
    b.js("change('#refMetric','size_mib')")
    b.wait("el('#refTrials').textContent.includes('文件元数据') && !el('#refTrials').textContent.includes('-video-')")
    b.js("click('[data-ref=dual]'),change('#refMetric','recall')")
    b.wait("document.querySelectorAll('#refTrials .bar').length===18 && el('#refMetric').value==='recall'")
    b.shot("reference-dual")
    b.js("click('#refView summary')")
    b.wait("el('#refTrials').innerText.includes('dual-replay')")
    b.js("change('#refMetric','dense_recall')")
    b.wait("document.querySelectorAll('#refTrials .bar').length===3 && el('#refTrials').innerText.includes('single-replay')")
    b.js("click('#closeDlg')")
    b.js("change('#family','coco_e2e')")
    b.wait("el('#modelCount').textContent==='3'")
    b.js("change('#family','osnet')")
    b.js("click('#models [data-model]')")
    b.js("click('#useModel')")
    b.wait("el('#dialog[open] #p-osnet_model')?.value.startsWith('osnet')")
    b.js("click('#closeDlg')")
    b.js("location.hash='lab'")
    b.wait("el('#results [data-run]')")
    b.shot("experiments")
    b.js("click('#reference')")
    b.wait("el('#dialog[open] #refPlot')?.innerText.includes('60.20') && document.querySelectorAll('.ref-bar').length===4")
    b.js("change('#refMetric','npu2_percent')")
    b.wait("el('#refPlot').innerText.includes('71.45')")
    b.shot("reference-schedule")
    b.js("click('[data-ref=input]')")
    b.wait("el('#refPlot').innerText.includes('6.549') && el('#refPlot').innerText.includes('0.102')")
    b.shot("reference-input")
    b.js("click('#closeDlg')")
    if b.js("!el('#nextPage').disabled"):
        b.js("click('#results input'),click('#nextPage')")
        b.wait("el('#pageNumber').textContent.startsWith('2 /') && !el('#results[aria-busy]')")
        b.js("click('#results input')")
        b.wait("!el('#compare').disabled")
        b.js("click('#prevPage')")
        b.wait("el('#pageNumber').textContent.startsWith('1 /') && el('#results tr.selected')")
        b.js("click('#clear')")
    b.js("click('#batches')")
    b.wait("el('#dialog[open] #matrix')")
    b.js("change('#matrix','multi-decode')")
    b.wait("document.querySelectorAll('#gridDetails tbody tr').length===3 && "
           "el('#gridDetails').innerText.includes('MPP') && !el('#gridDetails [data-channel]')")
    b.wait("el('#gridDetails tbody tr:last-child td:last-child').textContent==='—'")
    b.js("change('#matrix','multi-avc')")
    b.wait("document.querySelectorAll('#gridDetails tbody tr').length===4 && "
           "el('#gridDetails').innerText.includes('MPP') && !el('#gridDetails [data-channel]')")
    b.js("change('#matrix','dual-precision')")
    b.wait("document.querySelectorAll('#gridDetails tbody tr').length===9")
    b.shot("batch")
    b.js("change('#matrix','dual-ptq')")
    b.wait("document.querySelectorAll('#gridDetails tbody tr').length===9 && "
           "el('#gridDetails').innerText.includes('yolo26s_coco_fp16_int8')")
    if args.compare_matrix:
        inspect_batch_summary(b)
    else:
        b.js("click('#closeDlg')")
    if args.image:
        b.js("change('#query'," + json.dumps(args.image) + ")")
        b.wait("!el('#results[aria-busy]') && el('#results td[title]')?.title===" + json.dumps(args.image))
        b.js("click('#results [data-action=detail]')")
        b.wait("el('#dialog[open] #prepare,#dialog[open] #review')")
        b.js("click('#prepare,#review')")
        b.wait("el('#origin')?.innerText.includes('图片复核') && el('.hint-image').hidden")
        b.shot("image")
        b.js("location.hash='lab'")
        b.wait("el('#results [data-run]')")
    b.js("click('#archive')")
    b.wait("!el('#refresh').disabled")
    b.js("change('#query','replay')")
    b.wait("!el('#results[aria-busy]') && document.querySelectorAll('#results input').length>=2")
    b.js("click('#results input')")
    b.js("click('#results tr:nth-child(2) input')")
    b.js("click('#compare')")
    b.wait("el('#dialog[open] .comparison')")
    b.shot("compare")
    b.js("click('#closeDlg')")
    b.js("click('#results [data-action=detail]')")
    b.wait("el('#dialog[open] details')")
    b.shot("report")
    b.js("click('#closeDlg')")
    if args.video:
        b.js("location.hash='monitor/'+ " + json.dumps(args.video))
        b.wait("el('#sampleRun') && el('#sampleRun').value==='' && el('#telemetry').textContent.includes('请选择其他实验')")
        assert not b.js("!!el('#report')")
    b.js("location.hash='monitor'")
    b.wait("el('.cpu-grid')")
    b.settle(2000)
    b.shot("device")
    b.js("click('[data-inspect=run]')")
    b.wait("el('#report')")
    b.shot("samples")
    if args.soak:
        b.js("location.hash='monitor/'+ " + json.dumps(args.soak))
        b.wait("el('#minuteStats') && el('#sampleRun').value===" + json.dumps(args.soak), 35)
        with (args.runs / args.soak / "metrics.json").open() as stream:
            minutes = json.load(stream)["minutes"]
        assert b.js("document.querySelectorAll('#minuteStats tbody tr').length") == len(minutes)
        series = b.js("JSON.parse(el('#minuteStats .graph').dataset.plot).series[0]")
        assert series == [row["detection_fps"] for row in minutes]
        b.js("el('#minuteStats .plot svg').dispatchEvent(new KeyboardEvent('keydown',{key:'Home',bubbles:true}))")
        b.wait("el('#minuteStats .graph.inspecting')")
        b.shot("soak")
        b.js("click('[data-window=tail]')")
        b.wait("el('#minuteStats').hidden && !el('#sampleTail').hidden && el('#sampleTail .graph')")
        b.js("click('[data-window=full]')")
        b.wait("!el('#minuteStats').hidden && el('#sampleTail').hidden")
    if args.run and 'dual-replay' in args.run:
        if not b.js("Array.from(el('#sampleRun').options).some(o=>o.value===" + json.dumps(args.run) + ")"):
            b.js("location.hash='monitor/'+ " + json.dumps(args.run))
            b.wait("el('#sampleRun')?.value===" + json.dumps(args.run))
        b.js("change('#sampleRun'," + json.dumps(args.run) + ")")
        b.wait("el('#npuJobs')")
        b.js("el('#pipeline').scrollIntoView()")
        b.js("el('#pipeline .plot svg').dispatchEvent(new KeyboardEvent('keydown',{key:'Home',bubbles:true}))")
        b.wait("el('#pipeline .graph.inspecting .legend small')?.textContent !== '末次采样' && el('#pipeline .graph.inspecting')")
        b.shot("pipeline")
        b.js("el('#pipeline .plot svg').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}))")
        b.wait("!el('#pipeline .graph.inspecting')")
        b.js("el('#npuJobs').scrollIntoView()")
        b.shot("cores")
        b.js("window.scrollTo(0,0)")
        b.js("click('[data-inspect=dispatch]')")
        b.wait("el('#jobOpen') && el('#sampleRun').value===" + json.dumps(args.run), 60)
        assert b.js("document.querySelectorAll('.worker-grid .lane').length===3")
        assert b.js("Math.round((+el('.ticks span:last-child').textContent - "
                    "(+el('.ticks span:first-child').textContent))*1000) === +el('#jobWidth').value")
        assert b.js("!el('.task.osnet') || el('.worker-view').textContent.includes('osnet_x0_25')")
        b.shot("dispatch")
        b.js("change('#jobWidth',200)")
        b.wait("el('#jobWidth')?.value==='200' && el('#jobSeek')")
        b.js("click('#jobLast')")
        b.wait("el('#jobSeek') && el('#jobSeek').value===el('#jobSeek').max")
        b.js("change('#jobSeek',0)")
        b.wait("el('#jobOpen') && el('#jobSeek')?.value==='0'")
        b.js("click('.task.A')")
        b.wait("el('#jobDetail').innerText.includes('相机 A')")
        pair = b.js("el('#jobOpen').hash.split('/')[2]")
        b.js("click('#jobOpen')")
        b.wait("el('#position')?.dataset.pair===" + json.dumps(pair), 45)
        b.js("location.hash='monitor/'+ " + json.dumps(args.run))
        b.wait("el('#report')")
    open_trace_with_delayed_directory(b)
    if args.trace:
        # Exercise a pinned capture. Directory focus selects the matching page.
        if not b.js("Array.from(el('#sampleRun').options).some(o=>o.value===" + json.dumps(args.trace) + ")"):
            b.js("location.hash='monitor/'+ " + json.dumps(args.trace))
            b.wait("el('#sampleRun')?.value===" + json.dumps(args.trace) + " && el('#report')")
            b.js("click('[data-inspect=trace]')")
            b.wait("el('#sampleRun')?.value===" + json.dumps(args.trace) + " && !el('#frameId').disabled")
        else:
            b.js("change('#sampleRun'," + json.dumps(args.trace) + ")")
    elif b.js("!el('#sampleRun').value && !!el('#sampleRun option:not([disabled])')"):
        b.js("change('#sampleRun',el('#sampleRun option:not([disabled])').value)")
    if b.js("!!el('#sampleRun').value"):
        assert b.js("!el('#frameId').disabled")
        b.wait("el('#gauge')", 50)
        b.js("change('#frameId',0)")
        b.wait("!el('#gauge') && el('#telemetry').textContent.includes('有效的源帧号')")
        if args.recovery:
            check_trace_position(b)
        else:
            b.js("change('#frameId',2)")
            b.settle(300)
            b.wait("el('#gauge')", 50)
        b.wait("el('#traceLast')")
        for jump in ("Last", "Prev", "Next", "First", "Peak", "Drop"):
            button = "#trace" + jump
            to = b.js("el('" + button + "')?.dataset.jump || ''")
            if not to:
                assert jump in ("Peak", "Drop")
                continue
            before = b.js("el('#frameId').value")
            b.js("window.lastJump=el('" + button + "'), window.lastJump.click()")
            b.wait("!window.lastJump.isConnected && el('#gauge') && el('#frameId').value===" +
                   json.dumps(to), 30)
            print("Trace", jump, before, to, flush=True)
        b.shot("trace")
    b.js("click('#guide')")
    b.shot("guide")
    b.js("click('#closeDlg')")
    b.js("click('#service')")
    b.wait("el('#dialog[open] #logout')")
    b.js("click('#closeDlg')")
    if args.launch:
        launch(b, 'dual-replay', 7)
        b.shot("running")
        if args.recovery:
            check_reconnect(b)
        b.wait("!el('#stop') && el('#new') && el('#service.ready')", 45)
        b.shot("completed")
    if args.cancel:
        launch(b, 'dual-replay', 25)
        run_id = b.js("location.hash.split('/')[1]")
        b.js("location.hash='monitor'")
        b.wait("el('.cpu-grid')")
        b.settle(6000)
        b.shot("active")
        b.js("location.hash='work/'+ " + json.dumps(run_id))
        b.wait("el('#stop') && el('#position')?.innerText")
        b.js("click('#stop')")
        b.wait("el('#service.ready') && el('#new')", 25)
        assert next(r for r in history(args.runs) if r["run_id"] == run_id)["status"] == "cancelled"
        print("cancelled and released", run_id, flush=True)
    if args.batch:
        b.js("location.hash='lab'")
        b.wait("el('#results [data-run]')")
        b.js("click('#batches')")
        b.wait("el('#dialog[open] #matrix')")
        b.js("change('#matrix','handoff')")
        b.js("click('#batchRun')")
        b.wait("el('#stopGroup')")
        b.wait("el('#service.ready') && !el('#stopGroup') && el('#results [data-run]')", 100)
        b.js("click('#batches')")
        # Closed dialogs retain the previous batch list until history loads.
        batch = "#dialog[open] [data-batch][data-name=handoff]"
        b.wait(f"el('{batch}')?.innerText.includes('4 / 4')")
        b.js(f"click('{batch}')")
        b.wait("document.querySelectorAll('#results tr.selected').length===4")
        b.shot("group")
        b.js("click('#compare')")
        b.wait("document.querySelectorAll('#dialog[open] .comparison').length===4")
        b.js("click('#closeDlg')")
        print("batch complete and compared", flush=True)
    if args.camera:
        launch(b, 'single-camera', 7)
        b.wait("el('#origin').textContent.includes('USB 实摄') && el('#position').innerText!=='帧 1 / 1'")
        b.wait("el('#service.ready') && el('#new')", 25)
        run_id = b.js("location.hash.split('/')[1]")
        record = next(r for r in history(args.runs) if r["run_id"] == run_id)
        assert record["status"] == "completed" and record["metrics"]["web_output_fps"] > 0
        b.wait("el('#seek').max>4 && !el('#stop')")
        b.js("click('#overlays'),click('[data-flag=image]'),click('#closeDlg')")
        b.wait("sessionStorage.getItem('hidePixels')==='1' && el('.hint-image').hidden")
        b.js("change('#seek',0)")
        b.wait("el('#position').innerText.startsWith('帧 1 /')")
        # The JPEG ring is sparse. Without pixels the arrows must still visit
        # consecutive source events, including those with no published image.
        for i in (2, 3, 4):
            b.js("click('#next')")
            b.wait(f"el('#position').innerText.startsWith('帧 {i} /')")
        print("camera frame decoded and metadata stepping verified, no screenshot", run_id, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1536)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--runs", type=Path, default=RUNS, help="parent of the experiment folders to test")
    parser.add_argument("--run", help="replay experiment ID")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--first-run", action="store_true", help="test with a temporary empty history. "
                        "--upload imports a public clip and --launch executes it in the temporary directory")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--handoff", help="completed dual-handoff with ReID")
    parser.add_argument("--checks", help="same-source BDD dual replay with grouped global score")
    parser.add_argument("--trace", help="completed single-source Trace suitable for Web inspection")
    parser.add_argument("--soak", help="completed long MJPEG measurement with minute summaries")
    parser.add_argument("--video", help="reviewed public file video experiment")
    parser.add_argument("--image", help="completed public image experiment, prepare review if absent")
    parser.add_argument("--upload", type=Path, help="import a small public test clip into local storage")
    parser.add_argument("--upload-image", type=Path, help="import a small public photo into local storage")
    parser.add_argument("--cancel", action="store_true", help="cancel a real dual replay from the workbench")
    parser.add_argument("--batch", action="store_true", help="execute a four-case handoff batch and compare it")
    parser.add_argument("--camera", action="store_true", help="show an idle board camera for seven seconds, no screenshot")
    parser.add_argument("--compare-matrix", action="store_true", help="review a completed dual-schedule matrix")
    parser.add_argument("--recovery", action="store_true", help="inject transient request failures without changing stored records")
    parser.add_argument("--launch", action="store_true", help="run a real 7-second dual replay from the UI")
    args = parser.parse_args()
    args.runs = args.runs.resolve()
    existing = history(args.runs)
    if args.first_run and (args.run or args.camera or args.batch or (args.launch and not args.upload)):
        parser.error("use --first-run alone or with --upload [--launch], --upload-image or --read-only")
    if args.soak and not any(r["run_id"] == args.soak and r["status"] == "completed" for r in existing):
        parser.error("choose a completed soak")
    if not args.first_run and not any(r["kind"].endswith("replay") for r in existing):
        parser.error("run a dual-replay experiment first")
    if args.run and not any(r["run_id"] == args.run and r["kind"].endswith("replay") for r in existing):
        parser.error("choose a replay for --run")
    if any(r["kind"].endswith("camera") and r["status"] == "running" for r in existing):
        parser.error("finish camera runs before testing")
    token = secrets.token_urlsafe(24)
    with tempfile.TemporaryDirectory(prefix="vt-first-") as fresh:
        if args.first_run:
            # 老板卡可能仍保留本地归档。将首次使用的整个数据目录指向独立空工作区。
            root = Path(fresh)
            experiment_reports.DUAL_ARCHIVE = root / "archive"
            experiment_reports.CSV_ARCHIVE = root / "csv"
            workbench = Workbench(root / "runs", read_only=args.read_only, media_dir=root / "media")
        else:
            # Keep test uploads out of a user's library when an isolated run directory is selected.
            uploads = media.MEDIA if args.runs == RUNS.resolve() else args.runs.parent / "browser-media"
            workbench = Workbench(args.runs, read_only=args.read_only, media_dir=uploads, sources=(media.MEDIA,))
        with Server(0, workbench, token) as server:
            run_browser(server, token, args)
    print("WebKit and local server closed", flush=True)


def run_browser(server: Server, token: str, args: argparse.Namespace) -> None:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    browser = Browser(args.output, args.width, args.height)
    try:
        exercise(browser, f"http://127.0.0.1:{server.server_port}/#token={token}", args)
    finally:
        browser.close()
        server.shutdown()
        thread.join()


if __name__ == "__main__":
    main()
