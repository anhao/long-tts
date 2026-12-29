// long-tts · WebAssembly SIMD · inference only
// Network architecture adapted from simulacra-inc/chibi-tts, Apache-2.0. See NOTICE.
#include <wasm_simd128.h>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <string>
#include <memory>
#include <functional>
#include <cmath>
#include <random>
#include <cstring>
#include <unordered_map>
#include <array>
namespace longtts {
using namespace std;
using Emit=function<void(const float*,size_t)>;
struct Trace {double encode=0,acoustic=0,vocode=0,fft=0;int frames=0;};
extern "C" __attribute__((import_module("env"),import_name("clockMS"))) double clockMS();
extern "C" __attribute__((import_module("env"),import_name("fail"))) void fail(const char*);
static void check(bool ok,const char* s){if(!ok){fail(s);__builtin_trap();}}
constexpr float PI=3.14159265358979323846f;
struct Mat{
 int n=0,c=0;
 vector<float> data;
 Mat()=default;
 void trim(int before,int after){
  if(before||after){
   check(before>=0&&after>=0&&before+after<n,"bad crop");
   n-=before+after;
   if(before)memmove(data.data(),data.data()+size_t(before)*c,size_t(n)*c*4);
   data.resize(size_t(n)*c);
  }
 }
 Mat(int rows,int cols):n(rows),c(cols),data(rows*cols){}
 float* operator[](int i){return data.data()+i*c;}
 const float* operator[](int i)const{return data.data()+i*c;}
};
#include "kernels.h"
static inline float32x4_t exp4(float32x4_t x){
 x=vmaxq_f32(vdupq_n_f32(-60),vminq_f32(x,vdupq_n_f32(50)));
 auto q=vrndnq_f32(vmulq_n_f32(x,1.44269504089f));
 auto r=vfmsq_n_f32(x,q,.69314718056f);
 auto e=vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(q),vdupq_n_s32(127)),23));
 auto f=vfmaq_n_f32(vdupq_n_f32(.0416667f),r,.00833333f);
 f=vfmaq_f32(vdupq_n_f32(.1666667f),f,r);f=vfmaq_f32(vdupq_n_f32(.50f),f,r);
 f=vfmaq_f32(vdupq_n_f32(1),f,r);
 return vmulq_f32(e,vfmaq_f32(vdupq_n_f32(1),f,r));
}
static void silu(Mat& a,bool gelu=false){
 float *p=a.data.data();auto one=vdupq_n_f32(1);
 for(size_t j=0;j<a.data.size();j+=4){
  auto x=vld1q_f32(p+j);auto h=x;
  if(gelu)h=vmulq_f32(x,vfmaq_n_f32(vdupq_n_f32(1.59576912f),vmulq_f32(x,x),.071354816f));
  auto d=vaddq_f32(one,exp4(vnegq_f32(h)));
  auto r=vrecpeq_f32(d);r=vmulq_f32(r,vrecpsq_f32(d,r));
  vst1q_f32(p+j,vmulq_f32(x,r));
 }
}
struct Norm{
 vector<float> s,b;
 void apply(Mat& x,float eps=.00001f)const{
  for(int i=0;i<x.n;i++){
   auto z=vdupq_n_f32(0);auto w=z;
   float *p=x[i];
   for(int j=0;j<x.c;j+=4){auto v=vld1q_f32(p+j);z=vaddq_f32(z,v);w=vfmaq_f32(w,v,v);}
   float avg=vaddvq_f32(z)/x.c;
   float scale=1.f/sqrtf(max(0.f,vaddvq_f32(w)/x.c-avg*avg)+eps);
   for(int j=0;j<x.c;j+=4){
    auto h=vmulq_n_f32(vsubq_f32(vld1q_f32(p+j),vdupq_n_f32(avg)),scale);
    vst1q_f32(p+j,vfmaq_f32(vld1q_f32(b.data()+j),h,vld1q_f32(s.data()+j)));
   }
  }
 }
};
struct FFT{
 alignas(64) float cosT[1024],sinT[1024],hann[1024];
 int rev[1024];
 FFT(){
  for(int i=0;i<1024;i++){
   int j=0;for(int k=0;k<10;k++)j=(j<<1)|((i>>k)&1);
   rev[i]=j;hann[i]=.5f-.5f*cosf(i*2*PI/1024);
  }
  for(int h=1;h<1024;h*=2)for(int j=0;j<h;j++){
   cosT[h+j]=cosf(PI*j/h);sinT[h+j]=sinf(PI*j/h);
  }
 }
};
using U=u16string;
static U utf16(const string &s){
 U out;
 for(size_t i=0;i<s.size();){
  unsigned char a=s[i++];int extra=a<128?0:a<224?1:a<240?2:3;
  check(a<240 && (a<128||a>=194)&&i+extra<=s.size(),"text");
  int n=extra?(a&((1<<(6-extra))-1)):a;
  while(extra--){unsigned char b=s[i++];check((b&192)==128,"text");n=n*64+(b&63);}
  out.push_back((char16_t)n);
 }
 return out;
}
static const U dig=u"零一二三四五六七八九";
static bool digit(char16_t c){return c>=u'0'&&c<=u'9';}
static U spell(U s,bool verbatim=false){
 U out;
 for(int i=0;i<(int)s.size();i++){
  int v=s[i]-48;
  if(verbatim||s.size()>4||s[0]==u'0'){out+=dig[v];continue;}
  if(v==0)continue;
  if(i&&s[i-1]==u'0')out+=u'零';
  int rem=int(s.size())-i-1;
  if(i!=0||v!=1||rem!=1)out+=dig[v];
  if(rem)out+=u"个十百千"[rem];
 }
 return out;
}
static U numbers(const U&orig){
 U s=orig,out;
 for(char16_t& c:s){
  if(c>=u'０'&&c<=u'９')c=u'0'+(c-u'０');
  if(c==u'％')c=u'%';
 }
 for(size_t i=0;i<s.size();){
  bool neg=s[i]=='-'&&i+1<s.size()&&digit(s[i+1]);
  if(!digit(s[i])&&!neg){out+=s[i++];continue;}
  if(neg)i++;
  size_t j=i+1;while(j<s.size()&&digit(s[j]))j++;
  U a=s.substr(i,j-i);
  if(a.size()==4&&j+3<s.size()&&(s[j]=='-'||s[j]=='/')){
   size_t mid=j+1;
   while(mid<s.size()&&digit(s[mid]))mid++;
   if(mid<s.size()&&s[mid]==s[j]&&mid>j+1&&mid<=j+3){
    size_t stop=mid+1;
    while(stop<s.size()&&digit(s[stop]))stop++;
    if(stop>mid+1&&stop<=mid+3){
     U month=s.substr(j+1,mid-j-1),day=s.substr(mid+1,stop-mid-1);
     if(month.size()==2&&month[0]=='0')month.erase(0,1);
     if(day.size()==2&&day[0]=='0')day.erase(0,1);
     out+=spell(a,true)+u"年"+spell(month)+u"月"+spell(day)+u"日";
     i=stop;continue;
    }
   }
  }
  size_t pos=j;U fraction;
  if(pos+1<s.size()&&s[pos]=='.'&&digit(s[pos+1])){
   pos++;fraction+=u'点';
   while(pos<s.size()&&digit(s[pos]))fraction+=dig[s[pos++]-48];
  }
  bool celsius=pos<s.size()&&(s[pos]==u'℃'||s.substr(pos,2)==u"°C");
  if(celsius||(pos<s.size()&&s[pos]=='%')){
   if(neg)out+=celsius?u"零下":u"负";
   if(!celsius)out+=u"百分之";
   out+=spell(a)+fraction;
   if(celsius)out+=u"摄氏度";
   i=pos+(s[pos]==u'°'?2:1);continue;
  }
  if(neg)out+=u'负';
  if(a.size()<=2&&j+2<s.size()&&(s[j]==u':'||s[j]==u'：')&&digit(s[j+1])&&digit(s[j+2])){
   if(a.size()==2&&a[0]=='0')a.erase(0,1);
   U b=s.substr(j+1,2);
   out+=spell(a)+u"点"+(b==u"00"?U(u"整"):spell(b)+u"分");i=j+3;continue;
  }
  bool verb=(a.size()==4&&s.substr(j,1)==u"年")||s.substr(j,2)==u"号房"||s.substr(j,2)==u"房间";
  out+=spell(a,verb);
  if(j+1<s.size()&&s[j]=='.'&&digit(s[j+1])){
   out+=u'点';j++;while(j<s.size()&&digit(s[j]))out+=dig[s[j++]-48];
  }
  i=j;
 }
 return out;
}
struct Front{

 bool conversation=false;
 bool revised=false;
 bool mandarin=false;
 vector<uint16_t> base;unordered_map<char16_t,uint16_t> erhua;
 struct Entry{U k,v;};
 unordered_map<uint16_t,vector<Entry>> lex;
 int voc;
 void load(const vector<uint8_t>& buf,int n){
  voc=n;size_t cursor=0;
  auto read=[&](void *p,size_t n){check(cursor+n<=buf.size(),"truncated dictionary");memcpy(p,buf.data()+cursor,n);cursor+=n;};
  bool compact=buf.size()>=4&&!memcmp(buf.data(),"LXP2",4);
  if(compact)cursor=4;
  base.resize(0xa000-0x4e00);read(base.data(),2*base.size());
  uint32_t size;read(&size,4);check(size<100000,"dictionary length");
  U last;
  while(size--){
   uint16_t s=0;int prefix=0;
   if(compact){uint8_t code;read(&code,1);prefix=code>>4;s=code&15;}
   else read(&s,2);
   check(s>=2&&s<=12&&prefix<s&&size_t(prefix)<=last.size(),"dictionary item");
   U k(s,0),v(s,0);
   if(prefix)copy_n(last.data(),prefix,k.data());
   read(k.data()+prefix,(s-prefix)*2);
   if(compact){
    uint16_t mask=0;read(&mask,(s+7)/8);
    check(!(mask>>s),"dictionary mask");
    for(int j=0;j<s;j++){
     check(k[j]>=0x4e00&&k[j]<0xa000,"phrase character");
     if(mask&(1<<j))read(&v[j],2);
     else v[j]=base[k[j]-0x4e00];
     check((v[j]>>3)<voc&&(v[j]&7)>0&&(v[j]&7)<=5,"phrase reading");
    }
    last=k;
   }else read(v.data(),s*2);
   auto key=k[0];lex[key].push_back({std::move(k),std::move(v)});
  }
  if(cursor<buf.size()){
   uint32_t n=0;read(&n,4);check(n<128,"rhotics");
   for(uint32_t i=0;i<n;i++){
    uint16_t c=0,v=0;read(&c,2);read(&v,2);
    check((v>>3)<voc,"rhotic id");erhua[c]=v;
   }
  }
  check(cursor==buf.size(),"trailing dictionary data");
  for(auto &a:lex)sort(a.second.begin(),a.second.end(),[](const auto&x,const auto&y){return x.k.size()>y.k.size();});
 }
 static int symbol(char16_t c){
  if(c=='?'||c==u'？')return 2;
  if(c=='!'||c==u'！')return 3;
  if(c=='.'||c==u'。')return 1;
  if(c==u'…')return 5;
  if(U(u"，、；：,;: \r\t\n").find(c)!=U::npos)return 4;
  return 0;
 }
 U convert(const U& t,U* letters=nullptr)const{
  U a;
  for(size_t i=0;i<t.size();){
   bool matched=false;
   auto f=lex.find(t[i]);
   if(f!=lex.end())for(auto &e:f->second){
    if(t.compare(i,e.k.size(),e.k)==0){a+=e.v;i+=e.k.size();matched=true;break;}
   }
   if(!matched){
    auto c=t[i++];check(c>=0x4e00&&c<=0x9fff&&base[c-0x4e00]>0,"unmapped character");a+=char16_t(base[c-0x4e00]);
   }
  }
  // Preserve the 06 dictionary for old profiles. Only resolve a reading when
  // a local construction is strong enough to disambiguate the multiple senses.
  if(conversation)for(size_t j=0;j<t.size();++j){
   if(revised&&t[j]==u'还'){
    // The longest lexical match loses the sense at the end of a clause.
    // Distinguish the verb "return" from "still" and the lexical sequences
    // 还给你买了/还清楚/还车费. Do not change unrelated dictionary items.
    U left=t.substr(j>9?j-9:0,min<size_t>(9,j)),r=t.substr(j+1,9);
    auto end=[&](const U& s){return s.size()<=left.size()&&left.compare(left.size()-s.size(),s.size(),s)==0;};
    auto starts=[&](const U& s){return r.find(s)==0;};
    bool done=r.empty()||r==u"了"||r==u"吗"||r==u"吧"||r==u"呢"||r==u"了吗"||r==u"了吧";
    bool transitive=false;
    for(const auto* word:{u"借",u"欠",u"钥匙",u"押金",u"房卡",u"本书",u"笔钱",u"护照",u"书包",u"证件",u"把",u"贷款",u"车子",u"借款"})
     if(left.find(word)!=U::npos){transitive=true;break;}
    bool verb=false,adverb=false;
    for(const auto* word:{u"还不",u"归",u"偿",u"退",u"交",u"返",u"奉"})
     if(end(word)&&!starts(u"是")&&!starts(u"好")&&!starts(u"有")&&!starts(u"没")&&!starts(u"能")){verb=true;break;}
    if(done){
     for(const auto* word:{u"去",u"来",u"没",u"没法",u"要",u"得",u"再",u"记得",u"忘了",u"应该",u"怎么",u"何时",u"时候",u"不用",u"不想",u"不必",u"赶快",u"尽快",u"马上",u"现在",u"明天",u"已经",u"晚点",u"一会",u"一会儿",u"按时",u"及时",u"到期",u"先",u"后",u"一起",u"帮我",u"给你"})
      if(end(word)){verb=true;break;}
     verb|=transitive;
    }
    for(const auto* word:{u"款",u"贷",u"债",u"钱",u"书",u"伞",u"房卡",u"钥匙",u"押金",u"车",u"护照",u"证件",u"行李",u"回去",u"回来",u"到前台",u"到柜台",u"到原处",u"到图书馆",u"清了",u"完了",u"不起",u"得起",u"不了钱",u"不还钱"})
     if(starts(word)){verb=true;break;}
    if(starts(u"不还")&&(r.size()==2||starts(u"不还了")||starts(u"不还吗")))verb=true;
    if(starts(u"完")&&(r.size()==1||starts(u"完钱")||starts(u"完债")||starts(u"完书")||starts(u"完款")||starts(u"完贷")||starts(u"完了")||starts(u"完再")))verb=true;
    if((starts(u"你")||starts(u"我")||starts(u"他")||starts(u"她")||starts(u"您"))&&
       (r.size()==1||transitive||starts(r.substr(0,1)+u"的书")||starts(r.substr(0,1)+u"了")))verb=true;
    for(const auto* word:{u"清楚",u"给我买",u"给你买",u"给我带",u"给你带",u"给他带",u"给我做",u"给你做",u"给我发",u"给你发",u"给我留",u"给我打",u"给他打",u"书店",u"书写",u"车费",u"车上",u"车里"})
     if(starts(word)){adverb=true;break;}
    if(starts(u"完全")||starts(u"完好"))adverb=true;
    if(verb||adverb)a[j]=base[(adverb?u'孩':u'环')-0x4e00];
   }else if(t[j]==u'待'){
    if(j&&U(u"等接招款期静交对看优虐善侍留以盼迎").find(t[j-1])!=U::npos)continue;
    U right=t.substr(j+1,6);
    if(right.size()>1&&right.front()==u'了')right.erase(0,1);
    bool stay=false;
    if(right.find(u"会")==0&&right.find(u"会议")!=0&&right.find(u"会员")!=0)stay=true;
    for(const auto* word:{u"多久",u"几天",u"几晚",u"几分",u"几年",u"多长",u"一会",u"一阵",u"在",u"着",u"不下去",u"一晚",u"半天",u"上一阵",u"上一会",u"上一天",u"一段时间",u"一晚上"})
     if(right.find(word)==0){stay=true;break;}
    if(!stay&&right.size()>=2&&U(u"一二三四五六七八九十两").find(right[0])!=U::npos)
     stay=U(u"天晚年").find(right[1])!=U::npos||right.substr(1,3)==u"个小时"||right.substr(1,3)==u"分钟";
    if(stay)a[j]=(a[j]&~7)+1;
   }else if(t[j]==u'落'&&j>0&&t.compare(j,2,u"落在")==0){
    U left=t.substr(j>10?j-10:0,min<size_t>(10,j)),right=t.substr(j+2);
    if(!right.empty()&&right.front()==u'了')right.erase(0,1);
    bool carried=false,place=false;
    for(const auto* word:{u"行李",u"背包",u"钱包",u"手提包",u"包",u"手机",u"耳机",u"雨伞",u"护照",u"身份证",u"证件",u"房卡",u"银行卡",u"钥匙",u"眼镜",u"车票",u"机票",u"书包",u"电脑",u"充电器",u"随身物品",u"衣服",u"外套",u"帽子",u"手表",u"平板"})
     if(left.find(word)!=U::npos){carried=true;break;}
    if(carried)for(const auto* p:{u"房间",u"酒店",u"前台",u"柜台",u"车上",u"车里",u"车站",u"公车",u"公交",u"出租车",u"飞机",u"机场",u"高铁",u"家",u"宾馆",u"旅馆",u"宿舍",u"餐厅",u"店里",u"办公室",u"公司",u"教室",u"学校",u"座位",u"地铁",u"列车",u"大巴",u"咖啡",u"会议室",u"候机",u"安检",u"洗手间"})
     if(right.find(p)==0){place=true;break;}
    if(place&&left.find(u"滑")==U::npos&&left.find(u"坠")==U::npos&&left.find(u"掉")==U::npos)
      a[j]=(base[u'拉'-0x4e00]&~7)+4;
   }
  }
  U compact,chars;
  for(size_t i=0;i<a.size();i++){
   auto c=t[i];
   chars+=c;
   if(!mandarin&&i&&t[i-1]==c&&U(u"问听试走看坐聊尝查帮逛找").find(c)!=U::npos)a[i]=(a[i]&~7)+5;
   auto entry=erhua.find(c);
   if(entry!=erhua.end()&&i+1<t.size()&&t[i+1]==u'儿'&&(i+2==t.size()||U(u"童子科女媳时歌孙戏化少茶").find(t[i+2])==U::npos)){
    compact+=entry->second;i++;
   }else compact+=a[i];
  }
  a=std::move(compact);
  for(size_t i=0;i<a.size();i++){
   check((a[i]>>3)<voc&&(a[i]&7)>0&&(a[i]&7)<=5,"invalid tone");
   if(i&&chars[i]==u'一'&&chars[i-1]==u'第')a[i]=(a[i]&~7)+1;
   if(i+1==a.size())continue;
   int next=a[i+1]&7,s=a[i]&7;
   if(chars[i]==u'不'&&next==4)s=2;
   if(chars[i]==u'一'&&(i==0||chars[i-1]!=u'第')&&dig.find(chars[i+1])==U::npos)s=next==4?2:4;
   if(s==3&&next==3)s=2;
   a[i]=(a[i]&~7)+s;
  }
  if(letters)*letters=std::move(chars);
  return a;
 }
 struct Input{
  U units,glyph;
  vector<int> marks,commas,links;
  vector<float> shifts;
  vector<pair<int,int>> micro;
 };
 Input parse(const string& text,bool predictBreak=false)const{
  auto chars=numbers(utf16(text));Input x;x.units.push_back(8);x.glyph.push_back(0);x.marks.push_back(1);x.shifts.push_back(0);U part;
  for(size_t i=0;i<=chars.size();i++){
   char16_t c=i==chars.size()?u'。':chars[i];
   if(U(u"“”‘’「」（）《》").find(c)!=U::npos)continue;
   int mark=symbol(c);
   if(!mark){part+=c;continue;}
   if(part.empty())continue;
   U letters;auto s=convert(part,&letters);part.clear();
   check(s.size()<=254&&s.size()==letters.size(),"invalid utterance length");
   for(size_t j=0;j<s.size();j++){
    x.units.push_back(s[j]);x.glyph.push_back(letters[j]);x.marks.push_back(0);
   }
   if(c==u'，'||c==',')x.commas.push_back(int(x.units.size()));
   x.units.push_back(8);x.glyph.push_back(0);x.marks.push_back(mark);x.shifts.push_back(0);
  }
  check(x.units.size()>=3&&x.units.size()<=256&&x.glyph.size()==x.units.size(),"invalid utterance length");
  return x;
 }
};

static vector<uint8_t> bytes,dict;
struct VoiceFile {
 size_t cursor=0;
 void read(void* ptr,size_t n) {check(cursor+n<=bytes.size(),"truncated");memcpy(ptr,bytes.data()+cursor,n);cursor+=n;}
 unsigned num(){unsigned x; read(&x,4);return x;}
 template<class T> vector<T> vec(size_t n){vector<T> x(n);read(x.data(),sizeof(T)*n);return x;}
 vector<float> half(size_t n){
  static float lut[65536];
  static bool prepared=false;
  if(!prepared){
   for(unsigned i=0;i<65536;i++){
    int e=(i>>10)&31,sign=(i&32768)?-1:1;
    lut[i]=sign*ldexpf((e?1024:0)+(i&1023),max(1,e)-25);
   }
   prepared=true;
  }
  auto u=vec<uint16_t>(n);vector<float>x(n);for(size_t i=0;i<n;i++)x[i]=lut[u[i]];return x;
 }
 Linear lin(int a,int b){int k=(b+15)/16*16;return {a,b,half(a*k),vec<float>(k)};}
 Norm norm(int d){return {vec<float>(d),vec<float>(d)};}
};
static void jobs(int n,const function<void(int,int)>& f){f(0,n);}
static void add(Mat& x,const Mat& y){
 for(size_t i=0;i<x.data.size();++i)x.data[i]+=y.data[i];
}
struct Block{
 Norm n1,n2;Linear qkv,out,up,down;vector<float> dw,b;
 void load(VoiceFile& f){
  n1=f.norm(256);qkv=f.lin(256,768);out=f.lin(256,256);n2=f.norm(256);
  dw=f.vec<float>(1280);b=f.vec<float>(256);up=f.lin(256,768);down=f.lin(768,256);
 }
 void run(Mat& x,const Mat& rope){
  Mat h=x;n1.apply(h);Mat q=qkv(h);
  const int n=x.n;
  for(int i=0;i<n;i++){
   for(int j=0;j<512;j+=8){
    auto a=vld2q_f32(q[i]+j);auto c=vld2q_f32(rope[i]+(j%64));float32x4x2_t r;
    r.val[0]=vfmsq_f32(vmulq_f32(a.val[0],c.val[0]),a.val[1],c.val[1]);
    r.val[1]=vfmaq_f32(vmulq_f32(a.val[0],c.val[1]),a.val[1],c.val[0]);vst2q_f32(q[i]+j,r);
   }
  }
  jobs(4*((n+3)/4),[&](int first,int end){
   vector<float> scores(4*((n+3)/4));
   for(int t=first;t<end;t++){
    int i0=(t/4)*4,j=(t%4)*64;
    for(int i=i0;i<min(i0+4,n);i++){
     const float* a=q[i]+j;float mx=-1e30f;
     for(int k=0;k<n;k++){
      const float* v=q[k]+256+j;
      auto u0=vdupq_n_f32(0),u1=u0,u2=u0,u3=u0;
      for(int z=0;z<64;z+=16){
       u0=vfmaq_f32(u0,vld1q_f32(a+z),vld1q_f32(v+z));
       u1=vfmaq_f32(u1,vld1q_f32(a+z+4),vld1q_f32(v+z+4));
       u2=vfmaq_f32(u2,vld1q_f32(a+z+8),vld1q_f32(v+z+8));
       u3=vfmaq_f32(u3,vld1q_f32(a+z+12),vld1q_f32(v+z+12));
      }
      scores[k]=vaddvq_f32(vaddq_f32(vaddq_f32(u0,u1),vaddq_f32(u2,u3)))*.125f;mx=max(mx,scores[k]);
     }
     for(int k=0;k<n;k+=4)vst1q_f32(scores.data()+k,exp4(vsubq_f32(vld1q_f32(scores.data()+k),vdupq_n_f32(mx))));
     float sum=0;for(int k=0;k<n;k++)sum+=scores[k];
     for(int z=0;z<64;z+=32){
      float32x4_t acc[8]={};
      for(int k=0;k<n;k++){
       const float* v=q[k]+512+j+z;
       #pragma clang loop unroll(full)
       for(int p=0;p<8;p++)acc[p]=vfmaq_n_f32(acc[p],vld1q_f32(v+p*4),scores[k]);
      }
      for(int p=0;p<8;p++)vst1q_f32(h[i]+j+z+p*4,vmulq_n_f32(acc[p],1.f/sum));
     }
    }
   }
  });
  add(x,out(h));h=x;n2.apply(h);Mat y(n,256);
  for(int i=0;i<n;i++){
   memcpy(y[i],b.data(),1024);
   for(int k=max(-2,-i);k<=min(2,n-1-i);k++){
    const float* w=dw.data()+256*(k+2);
    for(int j=0;j<256;j+=4)vst1q_f32(y[i]+j,vfmaq_f32(vld1q_f32(y[i]+j),vld1q_f32(h[i+k]+j),vld1q_f32(w+j)));
   }
  }
  Mat e=up(y);silu(e,true);add(x,down(e));
 }
};
struct Stack{
 vector<Block> blocks;Norm norm;
 void load(VoiceFile& f,int n){blocks.resize(n);for(auto& z:blocks)z.load(f);norm=f.norm(256);}
 void run(Mat& x){
  Mat rope(x.n,64);
  for(int j=0;j<64;j+=2){
   float scale=powf(10000.f,-j/64.f);
   for(int i=0;i<x.n;i++){rope[i][j]=cosf(scale*i);rope[i][j+1]=sinf(scale*i);}
  }
  for(auto& b:blocks)b.run(x,rope);
  norm.apply(x);
 }
};
static Mat conv(const Mat& x,const Linear& p,const Norm& norm){
 Mat t(x.n,3*x.c);
 for(int i=0;i<x.n;i++)for(int j=-1;j<2;j++)if(i+j>=0&&i+j<x.n)memcpy(t[i]+(j+1)*x.c,x[i+j],x.c*4);
 auto y=p(t);silu(y,true);norm.apply(y);return y;
}
struct Model{
 Front front;FFT fft;
 vector<uint16_t> ids;vector<float> chars;
 vector<float> phones,tones,marks,expr,taps;
 Norm dn1,dn2;Linear ch,ctx,d1,d2,dout,position,trace,condition,harm,noise;
 Stack encoder,prosody,sound;
 vector<float> gaussian;

 Model(){
  VoiceFile f;
  check(f.num()==0x41303156&&f.num()==461,"format");
  unsigned n=f.num(),raw=f.num();check(raw==dict.size(),"lexicon");f.cursor+=n;
  front.mandarin=true;front.load(dict,461);ids=f.vec<uint16_t>(0xa000-0x4e00);
  phones=f.vec<float>(461*256);tones=f.vec<float>(6*256);marks=f.vec<float>(6*256);
  chars=f.half(3072*96);ch=f.lin(96,256);ctx=f.lin(4,256);expr=f.vec<float>(8*256);
  encoder.load(f,4);d1=f.lin(768,160);dn1=f.norm(160);d2=f.lin(480,160);dn2=f.norm(160);dout=f.lin(160,2);
  position=f.lin(7,256);prosody.load(f,2);trace=f.lin(256,3);condition=f.lin(3,256);
  sound.load(f,6);harm=f.lin(256,114);noise=f.lin(256,44);taps=f.vec<float>(23);
  check(f.cursor+4==bytes.size(),"bad model length");
  mt19937 rng(19);normal_distribution<float> normal;
  gaussian.resize(32768);for(float& x:gaussian)x=normal(rng);

 }
 Mat text(const Front::Input& tok,int style,vector<int>& dur){
  int n=tok.units.size();Mat c(n,4),u(n,96);vector<int> mk(n);
  for(int j=1,s=0;j<n;j++)if(tok.units[j]==8){
   for(int i=s;i<=j;i++){
    mk[i]=tok.marks[j];c[i][0]=expf(-.55f*max(0,j-1-i));c[i][1]=expf(-.55f*(i-s));
    c[i][2]=float(i-s)/max(1,j-s);c[i][3]=float(j==n-1);
   }
   s=j+1;
  }
  for(int i=0;i<n;i++){
   auto a=tok.glyph[i];unsigned id=a>=0x4e00&&a<0xa000?ids[a-0x4e00]:0;
   check(id<3072,"Model glyph");
   for(int k=0;k<96;k++)u[i][k]=chars[id*96+k];
  }
  Mat x=ctx(c),h=ch(u);auto e=expr.data()+style*256;
  for(int i=0;i<n;i++)for(int k=0;k<256;k++)
   x[i][k]+=phones[(tok.units[i]>>3)*256+k]+tones[(tok.units[i]&7)*256+k]+.44f*h[i][k]+(.16f+.53f*c[i][0])*marks[mk[i]*256+k]+e[k];
  encoder.run(x);
  auto pred=dout(conv(conv(x,d1,dn1),d2,dn2));
  int count=0;
  for(int i=0;i<n;i++){
   bool blank=tok.units[i]==8;
   int d=lrintf(expm1f(clamp(pred[i][0]+3.f,0.f,4.35f)));
   d=blank?clamp(d,2,pred[i][1]<-.6f?5:48):clamp(d,6,52);
   if(i==0)d=clamp(d,4,16);if(i==n-1)d=clamp(d,6,30);dur.push_back(d);count+=d;
   for(int j=0;j<256;j++)x[i][j]+=.42f*e[j];
  }
  check(count>8&&count<=1800,"Model length");
  Mat pos(count,7);int t=0;
  for(int d:dur)for(int j=0;j<d;j++,t++){
   float r=(j+.5f)/d;auto p=pos[t];
   p[0]=r;p[1]=1-r;p[2]=logf(float(d))/3;p[3]=expf(-.42f*j);p[4]=expf(.42f*(j-d+1));p[5]=cosf(r*3.14159f);p[6]=sinf(r*3.14159f);
  }
  Mat y=position(pos);t=0;
  for(int i=0;i<n;i++)for(int j=0;j<dur[i];j++,t++)for(int k=0;k<256;k++)y[t][k]+=x[i][k];
  return y;
 }
 float rnd(uint32_t i) const {
  i^=i>>16;i*=0x7feb352dU;i^=i>>15;i*=0x846ca68bU;i^=i>>16;
  return gaussian[i&32767];
 }
 template<int N> void ft(float* r,float* v,bool inverse)const{
  for(int j=0;j<N;j+=4){
   float a=r[j]+r[j+1],b=r[j]-r[j+1],c=r[j+2]+r[j+3],d=r[j+2]-r[j+3];
   float g=v[j]+v[j+1],h=v[j]-v[j+1],l=v[j+2]+v[j+3],m=v[j+2]-v[j+3];
   if(!inverse){d=-d;m=-m;}
   r[j]=a+c;r[j+1]=b-m;r[j+2]=a-c;r[j+3]=b+m;
   v[j]=g+l;v[j+1]=h+d;v[j+2]=g-l;v[j+3]=h-d;
  }
  for(int h=4;h<N;h*=2)for(int j=0;j<N;j+=2*h)for(int k=0;k<h;k+=4){
   int t=j+k;auto c=vld1q_f32(fft.cosT+h+k),s=vld1q_f32(fft.sinT+h+k);
   if(!inverse)s=vnegq_f32(s);
   auto xr=vld1q_f32(r+t),xi=vld1q_f32(v+t),yr=vld1q_f32(r+t+h),yi=vld1q_f32(v+t+h);
   auto re=vfmsq_f32(vmulq_f32(c,yr),s,yi),im=vfmaq_f32(vmulq_f32(s,yr),c,yi);
   vst1q_f32(r+t,vaddq_f32(xr,re));vst1q_f32(v+t,vaddq_f32(xi,im));
   vst1q_f32(r+t+h,vsubq_f32(xr,re));vst1q_f32(v+t+h,vsubq_f32(xi,im));
  }
 }
 float phaseAmp[257],phaseGain[257];
 template<int N> void synthesize(const Mat& weights,const vector<float>& src,int first,int stop,float* dst)const{
  constexpr int hop=N/4,steps=256/hop,scale=1024/N;
  alignas(64) float cr[N],ci[N],ar[N],ai[N],xr[N],xi[N];
  for(int j=max(0,first/hop-1);j<=(stop-1)/hop+2;j++){
   int center=j*hop,sub=min(weights.n*steps-1,j),t=sub/steps;
   auto w=weights[t];fill_n(cr,N,0.f);fill_n(ci,N,0.f);fill_n(ai,N,0.f);
   if constexpr(N==512){
    auto next=weights[min(weights.n-1,(sub+1)/2)];
    cr[0]=w[0]+next[0]+w[112+sub%2];
    for(int i=1;i<96;i++)cr[fft.rev[i]/scale]=2.f*(w[i]+next[i])/(4+i);
    for(int i=1;i<=16;i++)cr[fft.rev[N-i]/scale]=2.f*(w[95+i]+next[95+i])/(4+i);
   }else{
    cr[0]=2*w[0]+w[40+sub%4];
    for(int i=1;i<40;i++)cr[fft.rev[i]/scale]=4.f*w[i]/(4+i);
   }
   for(int i=0;i<N;i++){
    int idx=center+i-N/2;
    ar[fft.rev[i]/scale]=(idx>=0&&idx<(int)src.size())?src[idx]*fft.hann[i*scale]:0.f;
   }
   ft<N>(ar,ai,false);ft<N>(cr,ci,false);
   for(int i=0;i<=N/2;i++){
    float phase=ci[i],gain=expf(clamp(cr[i],-14.f,6.f));
    if constexpr(N==512){
     float field=0;
     for(int k=max(j-2,0);k<=min(j+2,weights.n*2+2);k++)field+=rnd(0x68020000u+k*257+i);
     phase+=field*phaseAmp[i];gain*=phaseGain[i];
    }
    float a=gain*cosf(phase),b=gain*sinf(phase),re=a*ar[i]-b*ai[i],im=a*ai[i]+b*ar[i];
    xr[fft.rev[i]/scale]=re;xi[fft.rev[i]/scale]=(i&&i<N/2)?im:0;
    if(i&&i<N/2){xr[fft.rev[N-i]/scale]=re;xi[fft.rev[N-i]/scale]=-im;}
   }
   ft<N>(xr,xi,true);
   for(int i=max(first,center-N/2);i<min(stop,center+N/2);i++){
    float den=1.5f;
    if(i<hop){float a=fft.hann[768+i*scale];den-=a*a;}
    int k=i-center+N/2;
    dst[i]+=xr[k]*fft.hann[k*scale]/(N*den);
   }
  }
 }
 static vector<float> smooth(const vector<float>& x,int k){
  vector<float> y(x.size());
  for(int i=0;i<(int)x.size();i++){
   int a=max(i-k,0),b=min(i+k+1,(int)x.size());for(int j=a;j<b;j++)y[i]+=x[j];y[i]/=b-a;
  }
  return y;
 }
 Trace say(const string& s,int style,Emit emit){
  Trace tr;double t0=clockMS();
  check(style>=0&&style<8,"Model style");
  auto tok=front.parse(s);vector<int> du;Mat y=text(tok,style,du);
  tr.encode=clockMS()-t0;int n=y.n;tr.frames=n;prosody.run(y);
  Mat pred=trace(y);vector<float> pitch(n),quiet(n);
  int k=0;for(size_t j=0;j<du.size();j++)for(int i=0;i<du[j];i++,k++){
   pitch[k]=pred[k][0];pred[k][1]=1/(1+expf(-pred[k][1]));
   if(tok.units[j]==8){
    quiet[k]=clamp((-pred[k][2]*2-2.3f)*.62f,0.f,1.f);
   }
  }
  auto low=smooth(pitch,1);quiet=smooth(quiet,2);
  for(int i=0;i<n;i++){
   pred[i][0]=.7f*pitch[i]+.3f*low[i];
   pitch[i]=logf(225.f)+clamp(pred[i][0]*4.5f,-13.f,13.f)*(.69314718f/12);
  }
  add(y,condition(pred));sound.run(y);tr.acoustic=clockMS()-t0-tr.encode;
  Mat a=harm(y),b=noise(y);
  for(int i=0;i<=256;i++){
   float f=i*24000.f/512,v=clamp((f-700)/1800,0.f,1.f),z=(f-3300)/1950;
   phaseAmp[i]=1.5f*v/sqrtf(5.f);phaseGain[i]=expf(v*(1.1f+2.1f*expf(-z*z))/8.686f);
  }
  const int total=n*256;
  vector<float> pulse(total),white(total),wave(total),final(total);
  vector<double> start(n+1);
  for(int i=0;i<n;i++){
   double f=pitch[i],d=(pitch[min(n-1,i+1)]-f)/256.;
   double cycles=exp(f)/24000*(abs(d)<1e-10?256.:expm1(d*256)/expm1(d));
   start[i+1]=fmod(start[i]+cycles,1.);
  }
  tr.vocode=clockMS()-t0-tr.encode-tr.acoustic;
  int filled=0,shaped=0;
  for(int lo=0;lo<total;){
   int hi=min(total,lo+(lo?256*144:256*40)),stop=min(total,hi+11);
   int to=min(n,(stop+511+255)/256);
   jobs(to-filled,[&](int begin,int end){
    for(int j=begin+filled;j<end+filled;j++){
     double phase=start[j],hz=exp(double(pitch[j])),factor=exp((pitch[min(n-1,j+1)]-pitch[j])/256.);
     for(int r=0;r<256;r++,hz*=factor){
      int i=j*256+r;white[i]=rnd(i+19);
      phase+=hz/24000.;if(phase>=1)phase-=1;
      float angle=float((phase>.5?phase-1:phase)*2*PI),h=10920.f/hz,m=floorf(h);
      float den=2*sinf(angle*.5f);
      float core=abs(den)<1e-6f?m:sinf((m+.5f)*angle)/den-.5f;
      pulse[i]=(core+(h-m)*cosf((m+1)*angle))*sqrtf(2/h);
     }
    }
   });filled=to;
   int tiles=(stop-shaped+767)/768;
   jobs(tiles,[&](int begin,int end){
    int l=shaped+begin*768,r=min(stop,shaped+end*768);
    synthesize<512>(a,pulse,l,r,wave.data());synthesize<256>(b,white,l,r,wave.data());
   });shaped=stop;
   for(int i=lo;i<hi;i++){
    float value=0;
    for(int p=max(0,11-i);p<min(23,total-i+11);p++)value+=wave[i+p-11]*taps[p];
    float ix=clamp((i+.5f)/256-.5f,0.f,float(n-1));int j=int(ix);
    value*=expf(-1.8f*(quiet[j]+(ix-j)*(quiet[min(n-1,j+1)]-quiet[j])));
    if(i<280)value*=i/279.f;if(i>=total-650)value*=(total-1-i)/649.f;
    final[i]=value;
   }
   emit(final.data()+lo,hi-lo);lo=hi;
  }
  tr.fft=clockMS()-t0-tr.encode-tr.acoustic-tr.vocode;
  return tr;
 }
};

static unique_ptr<Model> model;
static char text[1024];
static vector<float> audio;
static double firstTime;
extern "C" {
uint8_t* prepare(int len,int raw){
 check(len==18016326&&raw>0&&raw<2200000,"bad package");
 bytes.resize(len);dict.resize(raw);return bytes.data();
}
uint8_t* lexptr(){return dict.data();}
void init(){model=make_unique<Model>();vector<uint8_t>().swap(bytes);vector<uint8_t>().swap(dict);}
char* textbuf(){return text;}
int run(int style){
 audio.clear();double t=clockMS();
 model->say(text,style,[&](const float* data,size_t len){
  if(audio.empty())firstTime=clockMS()-t;
  audio.insert(audio.end(),data,data+len);
 });
 return audio.size();
}
float* samples(){return audio.data();}
double first(){return firstTime;}
}
}
