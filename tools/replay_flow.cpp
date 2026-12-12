// stdin: width height and row-major flow cells with reconstructed luma.
// stdout: dx dy confidence propagated, one row per cell.
#include "../src/core/FlowMath.h"
#include <iostream>
int main() {
    int w,h;
    if (!(std::cin >> w >> h) || w < 1 || h < 1 || w > 4096 || h > 4096) return 1;
    std::vector<fs::flow::FlowPropagationCell> cells(w*h);
    for (auto& c : cells)
        if (!(std::cin >> c.dx >> c.dy >> c.confidence >> c.sad >> c.uniqueness
              >> c.texture >> c.match >> c.edge >> c.luma)) return 2;
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        const auto r=fs::flow::PropagateLowTextureCell(cells,w,h,x,y,3,0.12f,0.12f,321.f);
        std::cout << r.cell.dx << ' ' << r.cell.dy << ' ' << r.cell.confidence
                  << ' ' << r.propagated << '\n';
    }
}
