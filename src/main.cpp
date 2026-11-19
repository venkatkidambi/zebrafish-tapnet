// Narrow, validated CZI reader for uncompressed, full-frame Gray16 time series.
// CZI layout: ZEISS ZISRAW file format, DV directory schema.
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <signal.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <libxml/parser.h>
#include <libxml/xpath.h>

extern char** environ;
namespace fs = std::filesystem;
[[noreturn]] static void fail(const std::string& s) { throw std::runtime_error(s); }
static void need(bool b, const std::string& s) { if (!b) fail(s); }

class Mapping {
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
public:
    size_t size = 0;
    explicit Mapping(const std::string& path) {
        fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) fail("Cannot open input: " + std::string(strerror(errno)));
        struct stat st{};
        if (fstat(fd_, &st) || st.st_size < 128 || !S_ISREG(st.st_mode)) {
            close(fd_); fail("Input must be a regular CZI file of at least 128 bytes");
        }
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) { close(fd_); fail("mmap failed"); }
        data_ = static_cast<const uint8_t*>(p);
    }
    ~Mapping() { if (data_) munmap(const_cast<uint8_t*>(data_), size); if (fd_ >= 0) close(fd_); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    const uint8_t* at(size_t off, size_t n) const {
        need(off <= size && n <= size - off, "Truncated CZI / invalid offset");
        return data_ + off;
    }
    template<class T> T get(size_t off) const {
        T v; std::memcpy(&v, at(off, sizeof(T)), sizeof(T)); return v;
    }
    bool tag(size_t off, const char* s) const {
        return std::memcmp(at(off, std::strlen(s)), s, std::strlen(s)) == 0;
    }
    size_t segment(size_t off, const char* s) const {
        need(tag(off,s), std::string("Expected segment ") + s);
        auto allocated = get<uint64_t>(off+16), used = get<uint64_t>(off+24);
        need(used <= allocated, "Invalid segment size");
        at(off+32, allocated);
        return off + 32 + (used ? used : allocated);
    }
};

struct Plane { int t=0,c=0,w=0,h=0; size_t pos=0, bytes=0, entrySize=0; };
static Plane entry(const Mapping& m, size_t p, size_t end) {
    need(p <= end && end-p >= 32, "Truncated directory entry");
    need(m.tag(p,"DV"), "Only DV directory entries are supported");
    need(m.get<int32_t>(p+2)==1, "Only Gray16 pixels are supported");
    need(m.get<int32_t>(p+14)==0, "Multipart CZI is unsupported");
    need(m.get<int32_t>(p+18)==0, "Compressed CZI is unsupported; use libCZI to decode it");
    need(m.get<uint8_t>(p+22)==0, "Pyramid CZI is unsupported");
    int n=m.get<int32_t>(p+28);
    need(n>=2 && n<=32 && size_t(n)*20 <= end-p-32, "Invalid dimension count");
    Plane out; out.pos=m.get<uint64_t>(p+6); out.entrySize=32+size_t(n)*20;
    std::set<std::string> seen;
    for (int i=0;i<n;++i) {
        size_t d=p+32+size_t(i)*20;
        std::string name(reinterpret_cast<const char*>(m.at(d,4)), strnlen(reinterpret_cast<const char*>(m.at(d,4)),4));
        need(seen.insert(name).second, "Duplicate dimension");
        int start=m.get<int32_t>(d+4), count=m.get<int32_t>(d+8), stored=m.get<int32_t>(d+16);
        need(count>0 && stored==count, "Subsampled or invalid dimensions are unsupported");
        if (name=="X" || name=="Y") {
            need(start==0, "Tiled / offset planes are unsupported");
            (name=="X" ? out.w : out.h)=count;
        } else {
            need(count==1 && start>=0, "Only one sample per non-spatial dimension is supported");
            if (name=="T") out.t=start;
            else if (name=="C") out.c=start;
            else need(start==0, "Multiple Z / scene / mosaic / view planes are unsupported");
        }
    }
    need(out.w>0 && out.h>0 && out.w<=65536 && out.h<=65536, "Invalid image dimensions");
    out.bytes=size_t(out.w)*out.h*2;
    return out;
}

struct Display { double low=0, high=65535, gamma=1; std::array<int,3> color{255,255,255}; };
struct Dataset {
    Mapping file;
    int width=0,height=0;
    std::map<int,std::map<int,size_t>> frames;
    std::map<int,Display> display;
    std::string xml;
    explicit Dataset(const std::string& path):file(path) {
        uint16_t endian=1;
        need(*reinterpret_cast<uint8_t*>(&endian)==1, "Little-endian host required");
        file.segment(0,"ZISRAWFILE");
        need(file.get<int32_t>(80)==0 && file.get<int32_t>(100)==0, "Multipart / unfinished CZI is unsupported");
        size_t dir=file.get<uint64_t>(84), end=file.segment(dir,"ZISRAWDIRECTORY");
        need(end>=dir+160,"Truncated directory");
        int count=file.get<int32_t>(dir+32);
        need(count>0 && size_t(count)<=(end-dir-160)/32, "Invalid directory count");
        size_t p=dir+160;
        for (int i=0;i<count;++i) {
            Plane a=entry(file,p,end); p+=a.entrySize;
            size_t subend=file.segment(a.pos,"ZISRAWSUBBLOCK");
            need(subend>=a.pos+80,"Truncated subblock");
            Plane b=entry(file,a.pos+48,subend);
            need(a.t==b.t && a.c==b.c && a.w==b.w && a.h==b.h && a.pos==b.pos,
                 "Subblock and directory disagree");
            uint32_t meta=file.get<uint32_t>(a.pos+32), attach=file.get<uint32_t>(a.pos+36);
            uint64_t bytes=file.get<uint64_t>(a.pos+40);
            size_t data=a.pos+32+std::max(size_t(256),16+b.entrySize);
            need(data<=subend && meta<=subend-data,"Invalid subblock metadata"); data+=meta;
            need(bytes==a.bytes && bytes<=subend-data && attach<=subend-data-bytes,"Invalid pixel payload");
            need(data%2==0,"Unaligned Gray16 pixels are unsupported");
            if (!width) {width=a.w;height=a.h;}
            need(width==a.w && height==a.h,"Variable frame dimensions are unsupported");
            need(frames[a.t].emplace(a.c,data).second,"Duplicate channel/time plane (possibly tiled CZI)");
        }
        const auto& first=frames.begin()->second;
        int prev=frames.begin()->first;
        for (const auto& [t,channels]:frames) {
            need(t==prev,"Missing time point"); ++prev;
            need(channels.size()==first.size(),"Missing channel at a time point");
            for (auto [c,off]:first) { (void)off; need(channels.count(c),"Inconsistent channels"); }
        }
        size_t meta=file.get<uint64_t>(92);
        if (meta) {
            size_t e=file.segment(meta,"ZISRAWMETADATA");
            need(e>=meta+288,"Truncated metadata");
            size_t n=file.get<uint32_t>(meta+32);
            need(n<=e-meta-288 && n<=64*1024*1024,"Invalid metadata XML size");
            xml.assign(reinterpret_cast<const char*>(file.at(meta+288,n)),n);
            readDisplay();
        }
        for (auto [c,off]:first) { (void)off; if (!display.count(c)) display[c]=Display{}; }
    }
    void readDisplay() {
        using Doc=std::unique_ptr<xmlDoc,decltype(&xmlFreeDoc)>;
        Doc doc(xmlReadMemory(xml.data(),int(xml.size()),"metadata.xml",nullptr,XML_PARSE_NONET|XML_PARSE_NOERROR|XML_PARSE_NOWARNING),xmlFreeDoc);
        need(bool(doc),"Invalid CZI XML metadata");
        need(!doc->intSubset && !doc->extSubset,"DTD in CZI metadata is unsupported");
        auto ctx=std::unique_ptr<xmlXPathContext,decltype(&xmlXPathFreeContext)>(xmlXPathNewContext(doc.get()),xmlXPathFreeContext);
        need(bool(ctx),"XML context allocation failed");
        auto nodes=std::unique_ptr<xmlXPathObject,decltype(&xmlXPathFreeObject)>(xmlXPathEvalExpression(BAD_CAST "//DisplaySetting/Channels/Channel",ctx.get()),xmlXPathFreeObject);
        if (!nodes || !nodes->nodesetval) return;
        for (int i=0;i<nodes->nodesetval->nodeNr;++i) {
            Display d;
            for (xmlNode* ch=nodes->nodesetval->nodeTab[i]->children;ch;ch=ch->next) {
                if (ch->type!=XML_ELEMENT_NODE) continue;
                xmlChar* raw=xmlNodeGetContent(ch); if (!raw) continue;
                std::string value(reinterpret_cast<char*>(raw)); xmlFree(raw);
                std::string name(reinterpret_cast<const char*>(ch->name));
                if (name=="Low") d.low=std::stod(value)*65535;
                else if (name=="High") d.high=std::stod(value)*65535;
                else if (name=="Gamma") d.gamma=std::stod(value);
                else if (name=="Color") {
                    need(value.size()==7 && value[0]=='#',"Expected #RRGGBB display color");
                    for (int j=0;j<3;++j) d.color[j]=std::stoi(value.substr(1+j*2,2),nullptr,16);
                }
            }
            need(std::isfinite(d.low) && std::isfinite(d.high) && d.high>d.low && std::isfinite(d.gamma) && d.gamma>0,"Invalid display range / gamma");
            display[i]=d;
        }
    }
};

struct Options {
    std::string input,output,encoder="auto",mode="linear",ffmpeg="ffmpeg";
    double fps=10;
    int factor=6, downsample=1, limit=0, channel=-1, threads=4;
    bool inspect=false;
};
static void help() {
    std::cout<<"Usage: czi-video INPUT.czi OUTPUT.mp4 [options]\n"
      "       czi-video INPUT.czi --inspect\n"
      "  --fps N            Source playback rate (default 10, not acquisition rate)\n"
      "  --factor N         Temporal upsampling factor, 1..256 (default 6)\n"
      "  --mode linear|motion  Fast native blend or FFmpeg motion compensation\n"
      "  --encoder auto|h264_videotoolbox|libx264|ffv1\n"
      "  --downsample N     Integer spatial box reduction (default 1)\n"
      "  --channel N        One channel in grayscale (default: color composite)\n"
      "  --limit N          Process only first N source frames\n"
      "  --threads N        FFmpeg worker threads (default 4)\n"
      "  --ffmpeg PATH      FFmpeg executable\n"
      "Existing output files are never overwritten. FFV1 requires .mkv.\n";
}
static Options options(int argc,char** argv) {
    Options o;
    for (int i=1;i<argc;++i) {
        std::string a=argv[i];
        if (a=="--help" || a=="-h") {help();std::exit(0);}
        if (a=="--inspect") {o.inspect=true;continue;}
        if (a.rfind("--",0)==0) {
            need(i+1<argc,"Missing value for "+a); std::string v=argv[++i]; size_t consumed=0;
            if (a=="--encoder") o.encoder=v;
            else if (a=="--mode") o.mode=v;
            else if (a=="--ffmpeg") o.ffmpeg=v;
            else if (a=="--fps") {o.fps=std::stod(v,&consumed);need(consumed==v.size(),"Invalid fps");}
            else {
                int n=std::stoi(v,&consumed);need(consumed==v.size(),"Invalid integer for "+a);
                if (a=="--factor") o.factor=n;
                else if (a=="--downsample") o.downsample=n;
                else if (a=="--limit") o.limit=n;
                else if (a=="--channel") {need(n>=0,"Channel must be nonnegative");o.channel=n;}
                else if (a=="--threads") o.threads=n;
                else fail("Unknown option: "+a);
            }
        } else if (o.input.empty()) o.input=a;
        else if (o.output.empty()) o.output=a;
        else fail("Unexpected argument: "+a);
    }
    need(!o.input.empty() && (o.inspect || !o.output.empty()),"Input/output required; see --help");
    need(std::isfinite(o.fps) && o.fps>0 && o.fps<=1000,"fps must be in (0,1000]");
    need(o.factor>=1 && o.factor<=256 && o.downsample>=1 && o.downsample<=256 && o.limit>=0 && o.threads>=1 && o.threads<=256,"Invalid numeric option");
    need(o.mode=="linear" || o.mode=="motion","Unknown interpolation mode");
    need(o.encoder=="auto" || o.encoder=="libx264" || o.encoder=="h264_videotoolbox" || o.encoder=="ffv1","Unknown encoder");
    return o;
}

// posix_spawnp passes literal arguments: paths never go through a shell.
static pid_t spawn(const std::vector<std::string>& args,int readfd=-1,int writefd=-1,bool quiet=false) {
    std::vector<char*> argv; for (const auto& a:args) argv.push_back(const_cast<char*>(a.c_str())); argv.push_back(nullptr);
    posix_spawn_file_actions_t actions; posix_spawn_file_actions_init(&actions);
    if (readfd>=0) {posix_spawn_file_actions_adddup2(&actions,readfd,STDIN_FILENO);posix_spawn_file_actions_addclose(&actions,readfd);}
    if (writefd>=0) posix_spawn_file_actions_addclose(&actions,writefd);
    if (quiet) posix_spawn_file_actions_addopen(&actions,STDERR_FILENO,"/dev/null",O_WRONLY,0);
    pid_t pid=0; int status=posix_spawnp(&pid,argv[0],&actions,nullptr,argv.data(),environ);
    posix_spawn_file_actions_destroy(&actions);
    if (status) fail("Cannot launch FFmpeg: "+std::string(strerror(status)));
    return pid;
}
static int waitChild(pid_t pid) {
    int status=0; pid_t r; do {r=waitpid(pid,&status,0);} while (r<0 && errno==EINTR);
    return r<0 ? -1 : (WIFEXITED(status) ? WEXITSTATUS(status) : -1);
}
static std::string encoder(const Options& o,int w,int h) {
    if (o.encoder!="auto") return o.encoder;
#ifdef __APPLE__
    std::vector<std::string> args{o.ffmpeg,"-v","error","-nostdin","-f","lavfi","-i",
        "color=black:s="+std::to_string(w)+"x"+std::to_string(h)+":r="+std::to_string(o.fps*o.factor),
        "-frames:v","1","-c:v","h264_videotoolbox","-allow_sw","0","-f","null","-"};
    if (waitChild(spawn(args,-1,-1,true))==0) return "h264_videotoolbox";
    std::cerr<<"VideoToolbox unavailable; using libx264 ultrafast.\n";
#else
    (void)w;(void)h;
#endif
    return "libx264";
}
class EncoderPipe {
    pid_t pid_=-1; int fd_=-1; std::string temp_,output_;
public:
    EncoderPipe(const Options& o,int w,int h,size_t frameCount,const std::string& codec):output_(o.output) {
        fs::path out=o.output;
        need(!fs::exists(out),"Output already exists: "+o.output);
        need(codec!="ffv1" || out.extension()==".mkv","FFV1 output must end in .mkv");
        need(codec=="ffv1" || out.extension()==".mp4","H.264 output must end in .mp4");
        temp_=(out.parent_path()/(out.stem().string()+".partial."+std::to_string(getpid())+out.extension().string())).string();
        need(!fs::exists(temp_),"Temporary output already exists");
        std::vector<std::string> args{o.ffmpeg,"-hide_banner","-loglevel","warning","-nostdin","-n",
            "-f","rawvideo","-pixel_format","rgb24","-video_size",std::to_string(w)+"x"+std::to_string(h),
            "-framerate",std::to_string(o.fps*(o.mode=="linear" ? o.factor : 1)),"-i","pipe:0","-an",
            "-filter_threads",std::to_string(o.threads)};
        std::string filter;
        if (o.mode=="motion") {
            // End padding gives minterpolate lookahead; -frames:v trims it to the exact endpoint.
            filter="tpad=stop_mode=clone:stop=3,minterpolate=fps="+std::to_string(o.fps*o.factor)+
                ":mi_mode=mci:mc_mode=obmc:me_mode=bilat:me=epzs:mb_size=16:search_param=16:vsbmc=0,";
        }
        filter+= codec=="ffv1" ? "format=gbrp" : "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p";
        args.insert(args.end(),{"-vf",filter,"-frames:v",std::to_string(frameCount),"-c:v",codec,"-threads",std::to_string(o.threads)});
        if (codec=="libx264") args.insert(args.end(),{"-preset","ultrafast","-crf","18"});
        else if (codec=="h264_videotoolbox") args.insert(args.end(),{"-allow_sw","0","-b:v","20M"});
        else args.insert(args.end(),{"-level","3"});
        if (codec!="ffv1") args.insert(args.end(),{"-movflags","+faststart"});
        args.push_back(temp_);
        int pipefd[2]; need(pipe(pipefd)==0,"pipe failed");
        try {pid_=spawn(args,pipefd[0],pipefd[1]);} catch (...) {close(pipefd[0]);close(pipefd[1]);throw;}
        close(pipefd[0]);fd_=pipefd[1];
    }
    ~EncoderPipe() {
        if (fd_>=0) close(fd_);
        if (pid_>0) {kill(pid_,SIGTERM);waitChild(pid_);}
        if (!temp_.empty()) unlink(temp_.c_str());
    }
    void write(const std::vector<uint8_t>& frame) {
        size_t offset=0;
        while (offset<frame.size()) {
            ssize_t n=::write(fd_,frame.data()+offset,frame.size()-offset);
            if (n<0 && errno==EINTR) continue;
            need(n>0,"FFmpeg pipe failed (check encoder errors above)"); offset+=size_t(n);
        }
    }
    void finish() {
        close(fd_);fd_=-1; int result=waitChild(pid_);pid_=-1;
        need(result==0,"FFmpeg failed with exit status "+std::to_string(result));
        // Atomic no-replace publication, including a concurrent creator of the target.
        need(link(temp_.c_str(),output_.c_str())==0,"Cannot publish output: "+std::string(strerror(errno)));
        unlink(temp_.c_str());temp_.clear();
    }
};

using Lut=std::array<std::array<uint8_t,3>,65536>;
static std::map<int,Lut> luts(const Dataset& d,int channel) {
    std::map<int,Lut> result;
    for (auto [c,off]:d.frames.begin()->second) {
        (void)off; if (channel>=0 && c!=channel) continue;
        const auto& s=d.display.at(c);auto& lut=result[c];
        for (int v=0;v<65536;++v) {
            double normalized=std::clamp((v-s.low)/(s.high-s.low),0.0,1.0);
            double intensity=s.gamma==1 ? normalized : std::pow(normalized,1.0/s.gamma);
            for (int k=0;k<3;++k) lut[v][k]=uint8_t(std::lround(intensity*(channel>=0 ? 255 : s.color[k])));
        }
    }
    need(!result.empty(),"Requested channel does not exist"); return result;
}
static void render(const Dataset& d,const std::map<int,size_t>& channels,const std::map<int,Lut>& tables,int down,std::vector<uint8_t>& dst) {
    int w=d.width/down,h=d.height/down;
    bool first=true;
    for (const auto& [c,lut]:tables) {
        auto* src=reinterpret_cast<const uint16_t*>(d.file.at(channels.at(c),size_t(d.width)*d.height*2));
        if (down==1) {
            for (size_t i=0,n=size_t(w)*h;i<n;++i) {
                const auto& rgb=lut[src[i]];
                for (int k=0;k<3;++k) dst[3*i+k]=first ? rgb[k] : uint8_t(std::min(255,int(dst[3*i+k])+rgb[k]));
            }
        } else {
            for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
                uint64_t sum=0;
                for (int dy=0;dy<down;++dy) for (int dx=0;dx<down;++dx)
                    sum+=src[size_t(y*down+dy)*d.width+x*down+dx];
                const auto& rgb=lut[(sum+down*down/2)/(down*down)];size_t i=(size_t(y)*w+x)*3;
                for (int k=0;k<3;++k) dst[i+k]=first ? rgb[k] : uint8_t(std::min(255,int(dst[i+k])+rgb[k]));
            }
        }
        first=false;
    }
}
static void blend(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,std::vector<uint8_t>& out,int k,int factor) {
    // Fixed-point multiply/add/shift; compiler vectorizes, with no per-pixel division.
    uint32_t wb=uint32_t((uint64_t(k)*65536+factor/2)/factor),wa=65536-wb;
    for (size_t i=0;i<a.size();++i) out[i]=uint8_t((uint32_t(a[i])*wa+uint32_t(b[i])*wb+32768)>>16);
}
int main(int argc,char** argv) {
    try {
        signal(SIGPIPE,SIG_IGN);
        auto start=std::chrono::steady_clock::now();Options o=options(argc,argv);Dataset d(o.input);
        std::cerr<<"CZI: "<<d.width<<"x"<<d.height<<", "<<d.frames.size()<<" time points, "<<d.frames.begin()->second.size()<<" channels, uncompressed Gray16\n";
        for (auto [c,off]:d.frames.begin()->second) {
            (void)off;auto s=d.display.at(c);
            std::cerr<<"  Channel "<<c<<": display ["<<s.low<<", "<<s.high<<"], gamma "<<s.gamma<<", RGB "<<s.color[0]<<","<<s.color[1]<<","<<s.color[2]<<"\n";
        }
        if (o.inspect) return 0;
        need(!fs::exists(o.output),"Output already exists: "+o.output);
        need(d.width%o.downsample==0 && d.height%o.downsample==0,"Downsample factor must divide both dimensions");
        int w=d.width/o.downsample,h=d.height/o.downsample;
        need(w>=1 && h>=1 && (o.mode!="motion" || (w>=32 && h>=32)),"Output too small for selected mode");
        size_t n=o.limit ? std::min(size_t(o.limit),d.frames.size()) : d.frames.size();
        need(o.mode!="motion" || n>=2,"Motion mode requires at least two source frames");
        size_t count=(n-1)*o.factor+1;
        auto tables=luts(d,o.channel);std::string codec=encoder(o,w,h);
        std::cerr<<"Output: "<<w<<"x"<<h<<", "<<count<<" frames at "<<o.fps*o.factor<<" fps; "<<o.mode<<", "<<codec<<"\n";
        EncoderPipe sink(o,w,h,count,codec);
        std::vector<uint8_t> previous(size_t(w)*h*3),next(previous.size()),mixed(previous.size());
        auto it=d.frames.begin();render(d,it->second,tables,o.downsample,previous);sink.write(previous);++it;
        for (size_t i=1;i<n;++i,++it) {
            render(d,it->second,tables,o.downsample,next);
            if (o.mode=="linear") for (int k=1;k<o.factor;++k) {blend(previous,next,mixed,k,o.factor);sink.write(mixed);}
            sink.write(next);previous.swap(next);
            if (i%16==0 || i+1==n) std::cerr<<"Source frames: "<<i+1<<"/"<<n<<"\n";
        }
        sink.finish();double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cerr<<"Done: "<<o.output<<"; "<<seconds<<" s elapsed, "<<count/seconds<<" output frames/s\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<"Error: "<<e.what()<<"\n";return 1; }
}
